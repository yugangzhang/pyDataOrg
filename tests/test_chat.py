"""The chat: one thread per room in a folder, shared by every GUI (and every
process) that reads it; pictures beside it; text and JSON to take away."""

import json
import multiprocessing
import os
import stat

import pytest

from pyDataOrg.web_app.components import chat

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def test_messages_come_back_in_order_with_rising_ids(tmp_path):
    chat.post(tmp_path, "alice", "hi", now=1.0)
    chat.post(tmp_path, "bob", "hey", now=2.0)
    got = chat.history(tmp_path)
    assert [(m["id"], m["user"], m["text"], m["ts"]) for m in got] == [
        (1, "alice", "hi", 1.0), (2, "bob", "hey", 2.0)]
    assert chat.last_id(tmp_path) == 2
    assert [m["text"] for m in chat.history(tmp_path, limit=1)] == ["hey"]


def test_an_empty_message_is_not_kept(tmp_path):
    assert chat.post(tmp_path, "x", "   ") is None
    assert chat.history(tmp_path) == [] and chat.last_id(tmp_path) == 0
    assert not chat.thread_file(tmp_path).exists()


def test_rooms_are_apart_and_names_are_file_safe(tmp_path):
    chat.post(tmp_path, "u", "in A", room="A")
    chat.post(tmp_path, "u", "in B", room="../B b")
    assert [m["text"] for m in chat.history(tmp_path, "A")] == ["in A"]
    assert [m["text"] for m in chat.history(tmp_path, "../B b")] == ["in B"]
    assert chat.thread_file(tmp_path, "../B b").parent == tmp_path


def test_a_line_that_cannot_be_read_is_skipped(tmp_path):
    chat.post(tmp_path, "u", "one")
    with open(chat.thread_file(tmp_path), "a") as handle:
        handle.write('{"torn": \n')
    chat.post(tmp_path, "u", "two")
    assert [(m["id"], m["text"]) for m in chat.history(tmp_path)] == [(1, "one"), (2, "two")]


def _post_many(folder, who, n):
    for i in range(n):
        chat.post(folder, who, f"{who}{i}")


def test_two_processes_never_share_an_id(tmp_path):
    procs = [multiprocessing.Process(target=_post_many, args=(tmp_path, w, 30)) for w in "ab"]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
    ids = [m["id"] for m in chat.history(tmp_path)]
    assert sorted(ids) == list(range(1, 61))


def test_a_picture_is_kept_beside_the_thread(tmp_path):
    m = chat.post(tmp_path, "alice", "", image=PNG, image_name="beam stop.png")
    assert m["text"] == "" and m["image"] == "000001_beam_stop.png"
    assert chat.image_file(tmp_path, chat.DEFAULT_ROOM, m["image"]).read_bytes() == PNG
    assert chat.image_file(tmp_path, chat.DEFAULT_ROOM, "999_none.png") is None
    assert chat.image_file(tmp_path, chat.DEFAULT_ROOM, None) is None


def test_a_picture_too_big_or_not_a_picture_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="png"):
        chat.post(tmp_path, "u", "x", image=b"abc", image_name="run.exe")
    monkeypatch.setattr(chat, "MAX_IMAGE", 10)
    with pytest.raises(ValueError, match="MB"):
        chat.post(tmp_path, "u", "x", image=PNG, image_name="a.png")
    assert chat.history(tmp_path) == []


def test_files_are_as_open_as_their_folder(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o777)
    chat.post(shared / "Chat", "u", "x", image=PNG, image_name="a.png")
    mode = lambda p: stat.S_IMODE(p.stat().st_mode)  # noqa: E731
    assert mode(shared / "Chat") == 0o777
    assert mode(chat.thread_file(shared / "Chat")) == 0o666
    assert mode(chat.images_dir(shared / "Chat")) == 0o777


def test_the_thread_is_taken_away_as_text_or_json(tmp_path):
    chat.post(tmp_path, "alice", "S14 next, 105 °C", now=1721490000.0)
    chat.post(tmp_path, "bob", "", image=PNG, image_name="q.png", now=1721490060.0)
    log = chat.export_log(tmp_path)
    assert log.startswith("# chat — room 'lab'")
    assert "alice: S14 next, 105 °C" in log and "[image: 000002_q.png]" in log
    assert [m["user"] for m in json.loads(chat.export_json(tmp_path))] == ["alice", "bob"]


def test_a_name_has_the_same_colour_each_time():
    assert chat.colour("Alice ") == chat.colour("alice") in chat.COLOURS
    assert len({chat.colour(n) for n in ("alice", "bob", "carol", "dan", "erin", "fay")}) >= 2


# --------------------------------------------------------------------------- the panel

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _page(folder):
    def script(folder):
        import streamlit as st
        from pyDataOrg.web_app.components.chat import chat_panel
        if st.session_state.get("signed"):
            st.session_state["_gp_name"] = st.session_state["signed"]
        chat_panel(folder, room="beamtime", key="t_chat", refresh_s=60)
    return AppTest.from_function(script, args=(str(folder),), default_timeout=30)


def test_the_panel_sends_as_the_signed_in_name_and_shows_the_thread(tmp_path):
    chat.post(tmp_path, "bob", "earlier note", room="beamtime")
    app = _page(tmp_path)
    app.session_state["signed"] = "Alice"
    app.run()
    assert not app.exception
    assert not [t for t in app.text_input if t.key == "t_chat_name"]   # the sign-in names you
    app.text_area(key="t_chat_text").set_value("try S48 at 95 °C")
    app.button[0].click().run()       # the form's Send
    assert not app.exception
    got = chat.history(tmp_path, "beamtime")
    assert [(m["user"], m["text"]) for m in got][-1] == ("Alice", "try S48 at 95 °C")
    shown = " ".join(m.value for m in app.markdown)
    assert "try S48 at 95 °C" in shown and "earlier note" in shown


def test_without_a_sign_in_the_panel_asks_a_name(tmp_path):
    app = _page(tmp_path)
    app.run()
    assert not app.exception
    app.text_input(key="t_chat_name").set_value("Qin").run()
    app.text_area(key="t_chat_text").set_value("hello")
    app.button[0].click().run()
    assert [(m["user"], m["text"]) for m in chat.history(tmp_path, "beamtime")] == [("Qin", "hello")]


def test_a_folder_that_cannot_be_written_is_said(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o555)
    try:
        app = _page(locked / "Chat")
        app.session_state["signed"] = "Alice"
        app.run()
        app.text_area(key="t_chat_text").set_value("hello")
        app.button[0].click().run()
        assert not app.exception
        assert any("cannot be written" in w.value for w in app.warning)
    finally:
        os.chmod(locked, 0o755)


# --------------------------------------------------------------------------- any file

def test_any_file_is_kept_beside_the_thread(tmp_path):
    import numpy as np
    import io
    buf = io.BytesIO()
    np.save(buf, np.arange(6.0).reshape(2, 3))
    m = chat.post(tmp_path, "qin", "recipes + data", files=[
        ("recipes.csv", b"proposal,cit_au\nP01,9.5\n"), ("run 1.npy", buf.getvalue()),
        ("fit.py", b"print(1)\n"), ("notes.docx", b"PK\x03\x04"), ("beam.png", PNG)])
    assert m["image"] == "000001_beam.png"                     # the picture shows
    assert [f["name"] for f in m["files"]] == ["recipes.csv", "run 1.npy", "fit.py",
                                               "notes.docx"]
    csv = chat.stored_file(tmp_path, chat.DEFAULT_ROOM, m["files"][0]["stored"])
    assert csv.read_bytes().startswith(b"proposal")
    head, more = chat.text_head(csv)
    assert head.splitlines()[1] == "P01,9.5" and not more
    npy = chat.stored_file(tmp_path, chat.DEFAULT_ROOM, m["files"][1]["stored"])
    assert chat.array_summary(npy) == "array float64, shape (2, 3)"
    assert [e["name"] for _, e in chat.all_files(tmp_path)][:1] == ["beam.png"]
    assert len(chat.all_files(tmp_path)) == 5
    assert "[file: recipes.csv]" in chat.export_log(tmp_path)
    assert chat.stored_file(tmp_path, chat.DEFAULT_ROOM, "../../etc/passwd") is None


def test_a_file_alone_is_a_message_and_a_big_one_is_refused(tmp_path, monkeypatch):
    assert chat.post(tmp_path, "u", "", files=[("a.txt", b"x")])["files"][0]["size"] == 1
    monkeypatch.setattr(chat, "MAX_FILE", 3)
    with pytest.raises(ValueError, match="MB"):
        chat.post(tmp_path, "u", "x", files=[("big.dat", b"12345")])
    assert len(chat.history(tmp_path)) == 1


# --------------------------------------------------------------------------- telling people

from pyDataOrg import notify  # noqa: E402

PEOPLE = [{"name": "WLiu", "login": "wliu1", "email": "wliu1@lab.gov",
           "phone": "(516) 555-0100", "carrier": "xfinity"},
          {"name": "Qin", "email": "qin@uni.edu"},
          {"name": "Pager", "phone": "6315550100", "carrier": "att"}]


def test_mentions_are_names_logins_or_addresses():
    assert notify.parse_mentions("hey @WLiu, cc @x@y.org and @WLiu.") == ["WLiu", "x@y.org"]
    assert notify.parse_mentions("mail me at a@b.com") == []      # an address alone is no @
    people, addresses, unknown = notify.resolve(
        "@wliu1 and @QIN look; @ext@z.com; @nobody", PEOPLE)
    assert [p["name"] for p in people] == ["WLiu", "Qin"]
    assert addresses == ["ext@z.com"] and unknown == ["nobody"]
    assert notify.resolve("@qin", PEOPLE)[0][0]["email"] == "qin@uni.edu"   # e-mail's name part


def test_deliver_mails_texts_once_each_and_never_raises():
    calls = []

    def send(to, subject, body):
        calls.append(to)
        return (to != "qin@uni.edu", "refused")

    out = notify.deliver("s", "b", PEOPLE, ["WLIU1@lab.gov", "c@d.org"], email=True,
                         sms=True, send=send)
    assert calls == ["wliu1@lab.gov", "5165550100@vtext.com", "qin@uni.edu",
                     "6315550100@mms.att.net", "c@d.org"]          # WLIU1@ once
    assert out["sent"] == ["WLiu", "WLiu (text)", "Pager (text)", "c@d.org"]
    assert out["failed"] == [("Qin", "refused")]
    out = notify.deliver("s", "b", PEOPLE[2:], email=True, sms=False, send=send)
    assert out["skipped"] == ["Pager"] and "no address/phone for Pager" in notify.summary(out)


def test_contacts_are_kept_as_json(tmp_path):
    path = notify.save_contacts(tmp_path / "Chat" / "contacts.json", PEOPLE + [{}])
    got = notify.load_contacts(path)
    assert [c["name"] for c in got] == ["WLiu", "Qin", "Pager"]
    assert got[0]["phone"] == "5165550100"
    assert notify.load_contacts(tmp_path / "none.json") == []


def test_mail_settings_are_this_users_own(tmp_path, monkeypatch):
    monkeypatch.setenv(notify.SMTP_ENV, str(tmp_path / "smtp.json"))
    assert notify.mail_settings() is None
    (tmp_path / "smtp.json").write_text('{"host": "smtp.example.org", "user": "u@x"}')
    assert notify.mail_settings()["host"] == "smtp.example.org"
    assert notify.how_mail_goes().startswith("SMTP smtp.example.org")


def _talking_page(folder, contacts):
    def script(folder, contacts):
        import streamlit as st
        from pyDataOrg.web_app.components.chat import chat_panel
        st.session_state["_gp_name"] = "Alice"
        chat_panel(folder, room="beamtime", key="t_chat", refresh_s=60, contacts=contacts)
    return AppTest.from_function(script, args=(str(folder), str(contacts)),
                                 default_timeout=30)


def test_the_panel_tells_the_people_ticked_and_mentioned(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send_mail",
                        lambda to, s, b, settings=None: (sent.append((to, s)) or (True, "")))
    contacts = notify.save_contacts(tmp_path / "contacts.json", PEOPLE)
    app = _talking_page(tmp_path, contacts)
    app.run()
    assert not app.exception
    app.text_area(key="t_chat_text").set_value("@Qin the 93 °C runs are in")
    app.multiselect(key="t_chat_tell").set_value(["WLiu"])
    app.button[0].click().run()
    assert not app.exception
    assert sorted(to for to, _ in sent) == ["qin@uni.edu", "wliu1@lab.gov"]
    assert sent[0][1].startswith("[beamtime] Alice: @Qin the 93")
    m = chat.history(tmp_path, "beamtime")[-1]
    assert m["text"].startswith("@Qin") and sorted(m["told"]) == ["Qin", "WLiu"]
    assert any("sent to" in s.value for s in app.success)


def test_a_plain_message_tells_nobody(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send_mail",
                        lambda to, s, b, settings=None: (sent.append(to) or (True, "")))
    app = _talking_page(tmp_path, notify.save_contacts(tmp_path / "c.json", PEOPLE))
    app.run()
    app.text_area(key="t_chat_text").set_value("beam is back")
    app.button[0].click().run()
    assert not app.exception and sent == []
    assert "told" not in chat.history(tmp_path, "beamtime")[-1]
