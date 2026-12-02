"""A chat for the people on a GUI: one thread per room, kept as files in a folder.

Every GUI that points at the same folder shares the thread — several people's
copies of an app on one server included (each runs its own process). A room
is three things in the folder:

* ``<room>.jsonl`` — one message per line, ``{"id", "user", "text", "ts"}``
  (``ts`` in epoch seconds), ``"image"`` when a picture was attached,
  ``"files"`` (``[{"name", "stored", "size"}]``) for any other file (text,
  a script, ``.npy``, a document …) and ``"told"`` for the people it was
  sent to by e-mail or text (:mod:`pyDataOrg.notify`);
* ``<room>_images/`` — the pictures, ``<room>_files/`` the other files,
  named by message id;
* ``<room>.lock`` — taken while a message is added, so two processes never
  give out the same id.

Lines are only appended; a line that cannot be read is skipped. A file or
folder made here is as open as the folder it is in (a folder every user may
write gives files every user may write). The core needs only the standard
library; :func:`chat_panel` draws it in Streamlit.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_ROOM = "lab"
MAX_TEXT = 4000
MAX_IMAGE = 8_000_000          # bytes
IMAGE_TYPES = ("png", "jpg", "jpeg", "gif", "webp")
MAX_FILE = 50_000_000          # bytes, a file that is not a picture
#: Files shown as text in the thread (the first lines), and their highlighting.
TEXT_TYPES = {"txt": None, "dat": None, "asc": None, "ascii": None, "csv": None,
              "tsv": None, "chi": None, "xy": None, "log": None, "out": None,
              "py": "python", "json": "json", "md": "markdown", "yaml": "yaml",
              "yml": "yaml", "toml": "toml", "ini": "ini", "cfg": "ini", "sh": "bash",
              "tex": "latex", "m": "matlab", "r": "r", "sql": "sql", "xml": "xml",
              "html": "html", "js": "javascript"}
#: Streamlit's text colours, so a name reads in a light and a dark theme.
COLOURS = ("blue", "green", "orange", "red", "violet")

_LOCK = threading.Lock()
_CACHE: Dict[str, Tuple[Tuple[float, int], List[dict]]] = {}


def clean_room(room: str) -> str:
    """A room's name as a file name: letters, digits and ``._-``."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(room or "").strip()).strip(".") or DEFAULT_ROOM


def thread_file(folder, room: str = DEFAULT_ROOM) -> Path:
    return Path(folder).expanduser() / f"{clean_room(room)}.jsonl"


def images_dir(folder, room: str = DEFAULT_ROOM) -> Path:
    return Path(folder).expanduser() / f"{clean_room(room)}_images"


def files_dir(folder, room: str = DEFAULT_ROOM) -> Path:
    return Path(folder).expanduser() / f"{clean_room(room)}_files"


def _open_as(path: Path, is_dir: bool = False) -> None:
    """Give *path* the openness of the folder it is in (best effort)."""
    try:
        mode = path.parent.stat().st_mode & 0o777
        os.chmod(path, mode if is_dir else mode & 0o666)
    except OSError:
        pass


def _make_dir(path: Path) -> None:
    missing = []
    p = path
    while not os.path.isdir(p):
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        d.mkdir(exist_ok=True)
        _open_as(d, is_dir=True)


class _Locked:
    """The room's lock file, taken for writing (``fcntl`` where there is one)."""

    def __init__(self, folder: Path, room: str):
        self.path = Path(folder) / f"{clean_room(room)}.lock"
        self.handle = None

    def __enter__(self):
        new = not os.path.exists(self.path)
        self.handle = open(self.path, "a")
        if new:
            _open_as(self.path)
        try:
            import fcntl
            fcntl.flock(self.handle, fcntl.LOCK_EX)
        except ImportError:        # Windows: one process at a time is what we get
            pass
        return self

    def __exit__(self, *exc):
        try:
            import fcntl
            fcntl.flock(self.handle, fcntl.LOCK_UN)
        except ImportError:
            pass
        self.handle.close()


def _read(path: Path) -> List[dict]:
    """The messages in *path*, oldest first (cached until the file changes)."""
    try:
        st = os.stat(path)
    except OSError:
        return []
    stamp = (st.st_mtime, st.st_size)
    with _LOCK:
        hit = _CACHE.get(str(path))
        if hit and hit[0] == stamp:
            return hit[1]
    messages = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue                       # a torn or hand-edited line
                if isinstance(m, dict) and "id" in m:
                    messages.append(m)
    except OSError:
        return []
    with _LOCK:
        _CACHE[str(path)] = (stamp, messages)
    return messages


def history(folder, room: str = DEFAULT_ROOM, limit: Optional[int] = None) -> List[dict]:
    """The room's messages, oldest first (the last *limit* if given)."""
    messages = list(_read(thread_file(folder, room)))
    return messages[-int(limit):] if limit else messages


def last_id(folder, room: str = DEFAULT_ROOM) -> int:
    """The newest message's id (0 for an empty room)."""
    messages = _read(thread_file(folder, room))
    return int(messages[-1]["id"]) if messages else 0


def _stem(name: str, fallback: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(str(name or fallback)).stem)[:40] or fallback


def post(folder, user: str, text: str, room: str = DEFAULT_ROOM, *,
         image: Optional[bytes] = None, image_name: str = "",
         files: Optional[List[Tuple[str, bytes]]] = None,
         told: Optional[List[str]] = None,
         now: Optional[float] = None) -> Optional[dict]:
    """Add a message to the room and return it; nothing (None) for an empty
    one (no text, no image, no file). *files* are ``(name, bytes)`` of any
    kind; a picture among them is the message's ``image`` when it has none.
    *told*: who was sent it (names). Raises ``ValueError`` for a picture over
    :data:`MAX_IMAGE` or of another type, a file over :data:`MAX_FILE`,
    ``OSError`` when the folder cannot be written."""
    text = str(text or "").strip()[:MAX_TEXT]
    image = bytes(image) if image else b""
    attached: List[Tuple[str, bytes]] = []
    for name, data in files or []:
        data = bytes(data or b"")
        suffix = Path(str(name or "")).suffix.lower().lstrip(".")
        if not image and suffix in IMAGE_TYPES and len(data) <= MAX_IMAGE:
            image, image_name = data, name
            continue
        if len(data) > MAX_FILE:
            raise ValueError(f"{name} is {len(data) / 1e6:.1f} MB; at most "
                             f"{MAX_FILE / 1e6:.0f} MB")
        attached.append((str(name or "file"), data))
    if not text and not image and not attached:
        return None
    suffix = ""
    if image:
        if len(image) > MAX_IMAGE:
            raise ValueError(f"the picture is {len(image) / 1e6:.1f} MB; at most "
                             f"{MAX_IMAGE / 1e6:.0f} MB")
        suffix = Path(str(image_name or "image.png")).suffix.lower().lstrip(".") or "png"
        if suffix not in IMAGE_TYPES:
            raise ValueError(f"a picture is one of {', '.join(IMAGE_TYPES)}, not .{suffix}")
    folder = Path(folder).expanduser()
    _make_dir(folder)
    path = thread_file(folder, room)
    with _Locked(folder, room):
        old = _read(path)
        mid = (int(old[-1]["id"]) if old else 0) + 1
        record: Dict[str, Any] = {"id": mid, "user": str(user or "").strip()[:40] or "?",
                                  "text": text, "ts": time.time() if now is None else float(now)}
        if image:
            pictures = images_dir(folder, room)
            _make_dir(pictures)
            name = f"{mid:06d}_{_stem(image_name, 'image')}.{suffix}"
            (pictures / name).write_bytes(image)
            _open_as(pictures / name)
            record["image"] = name
        if attached:
            store = files_dir(folder, room)
            _make_dir(store)
            record["files"] = []
            for i, (original, data) in enumerate(attached):
                ext = re.sub(r"[^A-Za-z0-9]", "", Path(original).suffix)[:10]
                name = f"{mid:06d}_{i}_{_stem(original, 'file')}" + (f".{ext}" if ext else "")
                (store / name).write_bytes(data)
                _open_as(store / name)
                record["files"].append({"name": Path(original).name[:120], "stored": name,
                                        "size": len(data)})
        if told:
            record["told"] = [str(t) for t in told][:20]
        new = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if new:
            _open_as(path)
    return record


def image_file(folder, room: str, stored: Optional[str]) -> Optional[Path]:
    """The picture a message carries (its ``image``), if it is there."""
    if not stored:
        return None
    path = images_dir(folder, room) / Path(str(stored)).name
    return path if os.path.isfile(path) else None


def stored_file(folder, room: str, stored: Optional[str]) -> Optional[Path]:
    """A file a message carries (an entry's ``stored``), if it is there."""
    if not stored:
        return None
    path = files_dir(folder, room) / Path(str(stored)).name
    return path if os.path.isfile(path) else None


def all_files(folder, room: str = DEFAULT_ROOM) -> List[Tuple[dict, dict]]:
    """Every attached file of the room, newest first: ``(message, entry)``;
    a picture is an entry ``{"name", "stored", "size", "image": True}``."""
    out = []
    for m in reversed(history(folder, room)):
        if m.get("image"):
            out.append((m, {"name": str(m["image"]).split("_", 1)[-1],
                            "stored": m["image"], "image": True}))
        for entry in m.get("files") or []:
            out.append((m, entry))
    return out


def text_head(path, lines: int = 40, max_bytes: int = 65_536) -> Tuple[str, bool]:
    """The first *lines* of a text file and whether there is more."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        return f"[cannot read: {exc}]", False
    text = raw[:max_bytes].decode("utf-8", errors="replace")
    rows = text.splitlines()
    return "\n".join(rows[:lines]), len(rows) > lines or len(raw) > max_bytes


def array_summary(path) -> str:
    """What a ``.npy`` holds (shape, type) without loading it."""
    try:
        import numpy as np
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        return f"array {a.dtype}, shape {tuple(a.shape)}"
    except Exception as exc:             # noqa: BLE001 - a summary only
        return f"not a plain array ({type(exc).__name__})"


def size_text(n: Any) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return ""
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000.0
    return ""


def when(ts: Any, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime(fmt)
    except (TypeError, ValueError, OverflowError, OSError):
        return str(ts)


def export_log(folder, room: str = DEFAULT_ROOM) -> str:
    """The thread as text: ``[YYYY-MM-DD HH:MM:SS] user: text``, a line each."""
    lines = [f"# chat — room '{clean_room(room)}'"]
    for m in history(folder, room):
        picture = f"  [image: {m['image']}]" if m.get("image") else ""
        attached = "".join(f"  [file: {f.get('name')}]" for f in m.get("files") or [])
        told = f"  [told: {', '.join(m['told'])}]" if m.get("told") else ""
        lines.append(f"[{when(m.get('ts'))}] {m.get('user', '?')}: {m.get('text', '')}"
                     f"{picture}{attached}{told}")
    return "\n".join(lines) + "\n"


def export_json(folder, room: str = DEFAULT_ROOM) -> str:
    """The thread as one JSON list."""
    return json.dumps(history(folder, room), indent=2, ensure_ascii=False)


def colour(user: str) -> str:
    """The same Streamlit colour for a name every time (case and spaces aside)."""
    digest = hashlib.md5(str(user or "?").strip().lower().encode()).hexdigest()
    return COLOURS[int(digest, 16) % len(COLOURS)]


# --------------------------------------------------------------------------- Streamlit

def _escape(s: str) -> str:
    return re.sub(r"([\\`*_\[\]<>#|~$])", r"\\\1", str(s))


def _who(key: str) -> Optional[str]:
    """The signed-in name (the GUI's sign-in), else the one typed for the chat."""
    import streamlit as st
    try:
        from .gui_presence import me
        name = me()
    except Exception:                    # noqa: BLE001 - no sign-in here
        name = None
    if not name:
        name = st.session_state.get("org_user")          # multi-user sign-in
    if name:
        return str(name)
    if f"{key}_name" not in st.session_state:
        try:
            import getpass
            st.session_state[f"{key}_name"] = getpass.getuser()
        except Exception:                # noqa: BLE001
            st.session_state[f"{key}_name"] = ""
    typed = st.text_input("Your name (shown with your messages)", key=f"{key}_name",
                          max_chars=40)
    return typed.strip() or None


def _tell(folder: Path, room: str, me: str, text: str, chosen: List[str],
          contacts_file, email: bool, sms: bool, attached: List[str],
          signature: str) -> Tuple[List[str], str, str]:
    """Send a message just posted to the people picked and the ``@X`` in
    it: ``(told, level, what was said)``. Nothing picked, no ``@`` → nothing."""
    from pyDataOrg import notify

    contacts = notify.load_contacts(contacts_file) if contacts_file else []
    by_label = {notify.label(c): c for c in contacts}
    people = [by_label[name] for name in chosen if name in by_label]
    mentioned, addresses, unknown = notify.resolve(text, contacts)
    people += [c for c in mentioned if c not in people]
    if not people and not addresses:
        return [], "", (f"No one answers to {', '.join('@' + u for u in unknown)} — "
                        "add them under 📇 People, or write a full @address."
                        if unknown else "")
    if not (email or sms):
        email = True                                 # someone was named: mail them
    first = (text.strip().splitlines() or ["(a file)"])[0]
    subject = f"[{room}] {me}: {first[:70]}"
    body = (f"{me} wrote in the chat '{room}':\n\n{text.strip()}\n"
            + ("".join(f"\n[attached: {a}]" for a in attached))
            + f"\n\n— {signature}\n")
    outcome = notify.deliver(subject, body, people, addresses, email=email, sms=sms)
    said = notify.summary(outcome)
    if unknown:
        said += f"; no one answers to {', '.join('@' + u for u in unknown)}"
    level = "warning" if outcome["failed"] or unknown or not outcome["sent"] else "success"
    return outcome["sent"], level, ("✉️ " + said)


def _people_editor(contacts_file, key: str, shown: str) -> None:
    import pandas as pd
    import streamlit as st
    from pyDataOrg import notify

    rows = notify.load_contacts(contacts_file)
    st.caption(f"Kept in `{shown}` — shared by everyone on this chat. **@name** in a "
               "message (or the *Tell* box) mails them; with 📱 ticked, a phone "
               "gets a text through its carrier (" + ", ".join(notify.CARRIER_GATEWAYS)
               + "; AT&T's gateway is closed: give an e-mail). Mail goes through "
               + notify.how_mail_goes() + ".")
    frame = pd.DataFrame(rows or [], columns=list(notify.FIELDS))
    edited = st.data_editor(
        frame, num_rows="dynamic", hide_index=True, width="stretch", key=f"{key}_people",
        column_config={
            "name": st.column_config.TextColumn("name", help="What @ answers to"),
            "login": st.column_config.TextColumn("login", help="Their sign-in / user name "
                                                 "(also answers to @)"),
            "email": st.column_config.TextColumn("e-mail"),
            "phone": st.column_config.TextColumn("phone (texts)", help="10 digits"),
            "carrier": st.column_config.SelectboxColumn(
                "carrier", options=[""] + list(notify.CARRIER_GATEWAYS)),
        })
    if st.button("💾 Save the people", key=f"{key}_people_save"):
        try:
            notify.save_contacts(contacts_file, edited.fillna("").to_dict(orient="records"))
        except OSError as exc:
            st.warning(f"Cannot write {shown}: {exc.strerror or exc}", icon="⚠️")
        else:
            st.success("Saved.", icon="💾")


def _show_files(folder: Path, room: str, m: dict, key: str) -> None:
    import streamlit as st

    for i, entry in enumerate(m.get("files") or []):
        name = str(entry.get("name") or entry.get("stored"))
        found = stored_file(folder, room, entry.get("stored"))
        size = size_text(entry.get("size"))
        if found is None:
            st.caption(f"📄 {_escape(name)} — [not there]")
            continue
        suffix = found.suffix.lower().lstrip(".")
        line = f"📄 **{_escape(name)}** · {size}"
        if suffix == "npy":
            line += f" · {array_summary(found)}"
        st.markdown(line)
        if suffix in TEXT_TYPES:
            head, more = text_head(found)
            with st.expander("show" + (" (the first lines)" if more else ""), expanded=False):
                st.code(head or "(empty)", language=TEXT_TYPES[suffix])


def chat_panel(folder, room: str = DEFAULT_ROOM, *, key: str = "chat",
               refresh_s: float = 5.0, limit: int = 200, shown_as=None,
               contacts=None, signature: str = "") -> None:
    """Draw the room: a box to write in (drop pictures, text, data, scripts,
    documents — any file), then the thread, newest first, refreshed every
    *refresh_s* seconds while it is on. Only the chat reruns — on a send or a
    refresh — never the rest of the page.

    *contacts* (a JSON file, :func:`pyDataOrg.notify.load_contacts`) lets a
    message be sent on by e-mail or text: to the people ticked in *Tell*, and
    to every ``@name`` / ``@address`` in it; 📇 People edits the list.
    *signature* closes such a mail (e.g. which GUI it came from).
    *shown_as* turns the folder into the text shown (e.g.
    ``pyDataOrg.core.pathmap.display_path``); default: as it is."""
    import streamlit as st

    folder = Path(folder).expanduser()
    shown = shown_as(folder) if shown_as else str(folder)
    contacts_file = Path(contacts).expanduser() if contacts else None
    signature = signature or f"sent from the chat in {shown}"

    def _send(me: str, nonce: int) -> None:
        """The Send button's callback: runs before the chat is drawn again, so
        the thread below already has the message and the file box is empty."""
        text = st.session_state.get(f"{key}_text", "")
        dropped = st.session_state.get(f"{key}_files_{nonce}") or []
        if not (str(text).strip() or dropped):
            return
        files = [(f.name, f.getvalue()) for f in dropped]
        chosen = list(st.session_state.get(f"{key}_tell") or [])
        email = bool(st.session_state.get(f"{key}_by_mail", True))
        sms = bool(st.session_state.get(f"{key}_by_text", False))
        try:
            record = post(folder, me, text, room, files=files)
        except ValueError as exc:
            st.session_state[f"{key}_said"] = ("warning", f"Not sent: {exc}.")
            return
        except OSError as exc:
            st.session_state[f"{key}_said"] = (
                "warning", f"Not sent: the chat folder {shown} cannot be written here "
                           f"({exc.strerror or exc}).")
            return
        st.session_state[f"{key}_nonce"] = nonce + 1          # a new, empty file box
        if contacts_file is None or record is None:
            return
        told, level, said = _tell(folder, room, me, str(text), chosen, contacts_file,
                                  email, sms, [n for n, _ in files], signature)
        if told:
            try:
                _note_told(folder, room, int(record["id"]), told)
            except OSError:              # a folder others' files cannot be replaced in
                pass
        if said:
            st.session_state[f"{key}_said"] = (level or "info", said)

    @st.fragment
    def _panel() -> None:
        me = _who(key)
        nonce = st.session_state.get(f"{key}_nonce", 0)
        st.file_uploader("📎 Attach or drop files — pictures, text / ASCII data, .npy, "
                         "scripts, documents …", accept_multiple_files=True,
                         key=f"{key}_files_{nonce}")
        names: List[str] = []
        if contacts_file is not None:
            from pyDataOrg import notify
            names = [notify.label(c) for c in notify.load_contacts(contacts_file)]
        with st.form(f"{key}_form", clear_on_submit=True, border=False):
            a, b = st.columns([6, 1], vertical_alignment="bottom")
            hint = " (@name tells someone)" if contacts_file is not None else ""
            a.text_area("Message", key=f"{key}_text", height=68,
                        placeholder=(f"Message as {me}{hint}…" if me
                                     else "Type your name above first"),
                        label_visibility="collapsed")
            if contacts_file is not None:
                c, d, e = st.columns([4, 1, 1], vertical_alignment="bottom")
                c.multiselect("Tell", names, key=f"{key}_tell",
                              placeholder="also send it to … (or write @name)",
                              label_visibility="collapsed")
                d.checkbox("✉️ e-mail", value=True, key=f"{key}_by_mail")
                e.checkbox("📱 text", value=False, key=f"{key}_by_text",
                           help="A text message to the phone of each person told "
                                "(through their carrier's gateway).")
            b.form_submit_button("Send", type="primary", width="stretch", disabled=not me,
                                 on_click=_send, args=(me or "", nonce))
        said = st.session_state.pop(f"{key}_said", None)
        if said:
            level, message = said if isinstance(said, tuple) else ("warning", said)
            {"success": st.success, "info": st.info}.get(level, st.warning)(
                message, icon="✉️" if level == "success" else "⚠️")

        a, b, c, d = st.columns([2, 1, 1, 1], vertical_alignment="center")
        live = a.toggle(f"🔄 New messages every {refresh_s:g} s", value=True,
                        key=f"{key}_live")
        b.button("↻ Now", key=f"{key}_now", width="stretch")
        c.download_button("⬇️ .log", data=export_log(folder, room),
                          file_name=f"chat_{clean_room(room)}.log", mime="text/plain",
                          key=f"{key}_log", width="stretch")
        d.download_button("⬇️ .json", data=export_json(folder, room),
                          file_name=f"chat_{clean_room(room)}.json",
                          mime="application/json", key=f"{key}_json", width="stretch")

        @st.fragment(run_every=refresh_s if live else None)
        def _thread() -> None:
            messages = history(folder, room, limit=limit)
            if not messages:
                st.info("No messages yet — say hi 👋")
                return
            with st.container(height=480):
                for m in reversed(messages):
                    who = str(m.get("user", "?"))
                    you = " (you)" if who == me else ""
                    told = (f" · ✉️ → {_escape(', '.join(m['told']))}"
                            if m.get("told") else "")
                    with st.chat_message(who, avatar=None):
                        st.markdown(f":{colour(who)}[**{_escape(who)}**{you}] "
                                    f"<span style='opacity:.55;font-size:.8em'>"
                                    f"{when(m.get('ts'), '%a %d %b %H:%M')}{told}</span>",
                                    unsafe_allow_html=True)
                        if m.get("text"):                 # its lines kept
                            st.markdown(str(m["text"]).replace("\n", "  \n"))
                        found = image_file(folder, room, m.get("image"))
                        if found is not None:
                            st.image(str(found), width=360)
                        elif m.get("image"):
                            st.caption(f"[picture {m['image']} is not there]")
                        _show_files(folder, room, m, key)

        _thread()

        attached = all_files(folder, room)
        if attached:
            def _name(i: int) -> str:
                m, entry = attached[i]
                return (f"{entry.get('name')} — {m.get('user', '?')}, "
                        f"{when(m.get('ts'), '%d %b %H:%M')}")
            a, b = st.columns([4, 1], vertical_alignment="bottom")
            i = a.selectbox("⬇️ A file from the chat", range(len(attached)),
                            format_func=_name, key=f"{key}_pick_file")
            m, entry = attached[i or 0]
            found = (image_file(folder, room, entry.get("stored")) if entry.get("image")
                     else stored_file(folder, room, entry.get("stored")))
            if found is not None:
                b.download_button("Download", data=found.read_bytes(),
                                  file_name=str(entry.get("name") or found.name),
                                  key=f"{key}_get_file", width="stretch")
        if contacts_file is not None:
            with st.expander("📇 People (who @name and *Tell* reach)", expanded=False):
                _people_editor(contacts_file, key, shown_as(contacts_file)
                               if shown_as else str(contacts_file))
        st.caption(f"Room `{clean_room(room)}` · kept in {shown} — everyone whose GUI "
                   "reads this folder sees the same thread.")

    _panel()


def _note_told(folder: Path, room: str, mid: int, told: List[str]) -> None:
    """Add who was told to message *mid*: its line is written again (under
    the room's lock), the rest of the file untouched."""
    path = thread_file(folder, room)
    with _Locked(folder, room):
        try:
            with open(path, encoding="utf-8") as handle:
                lines = handle.readlines()
        except OSError:
            return
        for i in range(len(lines) - 1, -1, -1):
            try:
                m = json.loads(lines[i])
            except ValueError:
                continue
            if isinstance(m, dict) and m.get("id") == mid:
                m["told"] = [str(t) for t in told][:20]
                lines[i] = json.dumps(m, ensure_ascii=False) + "\n"
                break
        else:
            return
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(lines), encoding="utf-8")
        mode = os.stat(path).st_mode & 0o777
        os.replace(tmp, path)
        try:
            os.chmod(path, mode)
        except OSError:
            pass


__all__ = ["DEFAULT_ROOM", "MAX_TEXT", "MAX_IMAGE", "MAX_FILE", "IMAGE_TYPES",
           "TEXT_TYPES", "COLOURS", "clean_room", "thread_file", "images_dir", "files_dir",
           "history", "last_id", "post", "image_file", "stored_file", "all_files",
           "text_head", "array_summary", "size_text", "when", "export_log",
           "export_json", "colour", "chat_panel"]
