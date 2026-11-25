"""Signing in says who you are: your name on the sign-in form (an account's
name is its username), the 👥 list of who is on this GUI on every page, and
the presence file a GUI hub reads (``$GUIHUB_PRESENCE/<port>.json``)."""

import hashlib
import json
import time

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

from pathlib import Path  # noqa: E402

from pyDataOrg.web_app.components import gui_presence as gp  # noqa: E402
from pyDataOrg.web_app.components.security import accounts_tag  # noqa: E402

HOME = Path(__file__).resolve().parents[1] / "pyDataOrg" / "web_app" / "Home.py"


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@pytest.fixture
def presence(tmp_path, monkeypatch):
    """Secure mode with the shared password ``pw``; presence files in the
    test's own folder, and no configuration file found."""
    for name in ("PYDATAORG_USERS_FILE", "PYDATAORG_CONFIG", "PYDATAORG_MODE",
                 "PYDATAORG_APP", "PYDATAORG_START_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PYDATAORG_SECURE_MODE", "1")
    monkeypatch.setenv("PYDATAORG_PASSWORD_HASH", _sha256("pw"))
    monkeypatch.setenv("PYDATAORG_ALLOWED_ROOTS", str(tmp_path))
    folder = tmp_path / "presence"
    monkeypatch.setenv(gp.ENV, str(folder))
    return folder


def _home():
    return AppTest.from_file(str(HOME), default_timeout=300).run()


def _who(app) -> str:
    return " ".join(m.value for m in app.sidebar.markdown if "On now" in m.value)


def _people(folder) -> list:
    return [row["user"] for rows in gp.read_all(folder).values() for row in rows]


def test_the_shared_password_asks_your_name_too(presence):
    app = _home()
    assert not app.exception
    assert [box.label for box in app.text_input] == ["Your name", "Password"]

    app.text_input[1].set_value("pw")
    app.button[0].click().run()                       # no name
    assert any("type your name" in e.value for e in app.error)

    app.text_input[0].set_value("Ann Lee")
    app.text_input[1].set_value("wrong")
    app.button[0].click().run()
    assert any("Invalid password" in e.value for e in app.error)
    assert not _who(app) and _people(presence) == []

    app.text_input[0].set_value("Ann Lee")
    app.text_input[1].set_value("pw")
    app.button[0].click().run()
    assert not app.exception
    assert "On now (1)" in _who(app) and "Ann Lee" in _who(app)
    rows = json.loads(next(presence.glob("*.json")).read_text())
    assert [(r["user"], r["app"], r["page"]) for r in rows] == \
        [("Ann Lee", "pyDataOrg", "Overview")]


def test_sign_out_asks_again_and_leaves_the_list(presence):
    app = _home()
    app.text_input[0].set_value("Ann")
    app.text_input[1].set_value("pw")
    app.button[0].click().run()
    assert _people(presence) == ["Ann"]

    app.button(key="_gp_out").click().run()
    assert not app.exception
    assert [box.label for box in app.text_input] == ["Your name", "Password"]
    assert _people(presence) == []


def test_an_account_is_on_under_its_username(presence, tmp_path, monkeypatch):
    conf = tmp_path / "pydataorg.conf"
    conf.write_text(
        "[application]\naccess_mode = user\n\n[users]\nalice = user\n\n"
        f"[user:alice]\npassword_hash = {_sha256('alice-pw')}\n"
        f"roots =\n    {tmp_path}\n")
    monkeypatch.setenv("PYDATAORG_CONFIG", str(conf))
    monkeypatch.delenv("PYDATAORG_PASSWORD_HASH")

    app = _home()
    assert [box.label for box in app.text_input] == ["Username", "Password"]
    app.text_input[0].set_value("Alice")
    app.text_input[1].set_value("nope")
    app.button[0].click().run()
    assert any("Invalid username or password" in e.value for e in app.error)

    app.text_input[0].set_value("Alice")
    app.text_input[1].set_value("alice-pw")         # an INI account signs in
    app.button[0].click().run()
    assert not app.exception
    assert any("Signed in as **alice** (user)" in c.value
               for c in app.sidebar.caption)
    assert "alice" in _who(app)
    assert _people(presence) == ["alice"]


def test_local_mode_asks_nothing_and_writes_no_presence(presence, monkeypatch):
    monkeypatch.delenv("PYDATAORG_SECURE_MODE")
    monkeypatch.delenv("PYDATAORG_PASSWORD_HASH")
    app = _home()
    assert not app.exception
    assert not [box for box in app.text_input if box.label == "Your name"]
    assert not presence.exists()


def test_changing_the_accounts_ends_remembered_sign_ins():
    one = {"alice": {"password": _sha256("1")}}
    assert accounts_tag(one) == accounts_tag({"alice": {"password_hash": _sha256("1")}})
    assert accounts_tag(one) != accounts_tag({"alice": {"password": _sha256("2")}})
    assert accounts_tag(one) != accounts_tag(
        {**one, "bob": {"password": _sha256("3")}})


# ---------------------------------------------------------------------------
# The presence module itself (standard library only)
# ---------------------------------------------------------------------------

def test_presence_rows_are_written_merged_and_expire(tmp_path):
    p = gp.Presence("5901", "pyDataOrg", tmp_path)
    t = 1000.0
    p.beat("k1", "  Ann\n  Lee ", page="Overview", now=t)
    p.beat("k2", "Bob", now=t + 1)
    p.beat("k3", "Bob", now=t + 2)                  # a second tab
    rows = json.loads((tmp_path / "5901.json").read_text())
    assert {r["user"] for r in rows} == {"Ann Lee", "Bob"}
    on = gp.read_all(tmp_path, now=t + 3)["5901"]
    assert [(r["user"], r["tabs"]) for r in on] == [("Ann Lee", 1), ("Bob", 2)]
    assert gp.read_all(tmp_path, now=t + gp.STALE_S + 5) == {}


def test_a_remembered_sign_in_rests_on_the_password(tmp_path, monkeypatch):
    monkeypatch.setenv(gp.ENV, str(tmp_path / "presence"))
    token = gp.remember("5901", "Ann", "hash-1")
    assert gp.recall("5901", token, "hash-1") == "Ann"
    assert gp.recall("5901", token, "hash-2") is None   # a new password ends it
    token = gp.remember("5901", "Ann", "hash-1")
    gp.forget("5901", token)
    assert gp.recall("5901", token, "hash-1") is None
    stored = tmp_path / "signins" / "5901.json"
    assert oct(stored.stat().st_mode & 0o777) == "0o600"
    assert token not in stored.read_text()


def test_an_unwritable_folder_never_stops_a_page(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    p = gp.Presence("5901", "pyDataOrg", locked / "sub")
    p.beat("k", "Zoe", now=time.time())
    assert p.online()[0]["user"] == "Zoe"
