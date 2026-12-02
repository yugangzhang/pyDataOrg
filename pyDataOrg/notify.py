"""Tell people: e-mail, and text messages through a carrier's e-mail-to-SMS gateway.

A contact is a dict ``{"name", "login", "email", "phone", "carrier"}`` (any
may be empty); a list of them is kept as JSON (:func:`load_contacts`,
:func:`save_contacts`). ``@X`` in a text names someone: ``X`` is an e-mail
address, or a contact's name, login or the part of their address before
the ``@`` (:func:`parse_mentions`, :func:`resolve`).

Mail goes out through an SMTP server when this user has one set up —
:func:`mail_settings`, a JSON file ``{"host", "port", "user", "password",
"sender", "starttls"}`` at ``$PYDATAORG_SMTP`` or
``~/.config/pyDataOrg/smtp.json``, readable by its owner only — else through
the machine's own ``sendmail`` (which may land in a spam folder), else not
at all. The password is never written anywhere by this module.

:func:`deliver` never raises: it says what went out and what did not.
Standard library only.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import smtplib
import subprocess
from email.mime.text import MIMEText
from email.utils import formataddr
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

#: Carrier → e-mail-to-SMS (MMS) gateway. AT&T closed its gateway in 2025:
#: give an AT&T phone's owner an e-mail instead.
CARRIER_GATEWAYS: Dict[str, str] = {
    "verizon": "vzwpix.com",
    "xfinity": "vtext.com",          # Xfinity Mobile runs on Verizon
    "tmobile": "tmomail.net",
    "att": "mms.att.net",
}
FIELDS = ("name", "login", "email", "phone", "carrier")
SMTP_ENV = "PYDATAORG_SMTP"
#: At most this many addresses for one message — a typo never mails a list.
MAX_RECIPIENTS = 12

_MENTION = re.compile(
    r"(?<![\w.])@([A-Za-z0-9][A-Za-z0-9._+\-]*(?:@[A-Za-z0-9._\-]+\.[A-Za-z]{2,})?)")


# --------------------------------------------------------------------------- contacts

def clean_contact(row) -> Dict[str, str]:
    """A contact with every field, stripped; the phone as digits only."""
    row = dict(row or {})
    out = {k: str(row.get(k) or "").strip() for k in FIELDS}
    out["phone"] = "".join(ch for ch in out["phone"] if ch.isdigit())
    out["carrier"] = out["carrier"].lower()
    return out


def load_contacts(path) -> List[Dict[str, str]]:
    """The contacts kept at *path* (none when it is not there or unreadable)."""
    try:
        with open(Path(path).expanduser(), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return []
    rows = data.get("contacts", []) if isinstance(data, dict) else data
    rows = [clean_contact(r) for r in rows if isinstance(r, dict)]
    return [r for r in rows if r["name"] or r["email"] or r["phone"]]


def save_contacts(path, rows: Iterable) -> Path:
    """Write *rows* to *path* (a new file as open as its folder)."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [clean_contact(r) for r in rows]
    rows = [r for r in rows if r["name"] or r["email"] or r["phone"]]
    new = not os.path.exists(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"contacts": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, path)
    if new:
        try:
            os.chmod(path, path.parent.stat().st_mode & 0o666)
        except OSError:
            pass
    return path


def label(contact: Dict[str, str]) -> str:
    """How a contact is named on a page."""
    c = clean_contact(contact)
    return c["name"] or c["login"] or c["email"] or c["phone"]


# --------------------------------------------------------------------------- @mentions

def parse_mentions(text: str) -> List[str]:
    """The ``@X`` tokens of *text* in order, each once (``X``: an address or a name)."""
    out: List[str] = []
    for token in _MENTION.findall(str(text or "")):
        token = token.rstrip("._-")
        if token and token not in out:
            out.append(token)
    return out


def _is_address(token: str) -> bool:
    return "@" in token and "." in token.rsplit("@", 1)[-1]


def resolve(text: str, contacts: Sequence) -> Tuple[List[dict], List[str], List[str]]:
    """``(people, addresses, unknown)`` for the ``@X`` in *text*: contacts
    found by name, login or address (case aside), bare addresses, and the
    names no contact answers to."""
    keys: Dict[str, dict] = {}
    for contact in map(clean_contact, contacts or []):
        for value in (contact["name"], contact["login"], contact["email"],
                      contact["email"].split("@")[0]):
            if value:
                keys.setdefault(value.lower(), contact)
    people: List[dict] = []
    addresses: List[str] = []
    unknown: List[str] = []
    for token in parse_mentions(text):
        found = keys.get(token.lower())
        if found is not None:
            if found not in people:
                people.append(found)
        elif _is_address(token):
            if token not in addresses:
                addresses.append(token)
        else:
            unknown.append(token)
    return people, addresses, unknown


# --------------------------------------------------------------------------- sending

def settings_file() -> Path:
    return Path(os.environ.get(SMTP_ENV) or "~/.config/pyDataOrg/smtp.json").expanduser()


def mail_settings() -> Optional[Dict]:
    """This user's SMTP server (see the module), or None."""
    try:
        with open(settings_file(), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("host"):
        return None
    return data


def sendmail_path() -> Optional[str]:
    for candidate in (shutil.which("sendmail"), "/usr/sbin/sendmail", "/usr/lib/sendmail"):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def how_mail_goes() -> str:
    """One line: through what mail would leave here."""
    smtp = mail_settings()
    if smtp:
        return f"SMTP {smtp['host']} as {smtp.get('sender') or smtp.get('user') or '?'}"
    if sendmail_path():
        return "this machine's sendmail (no SMTP set up; may land in spam)"
    return "nothing — no SMTP set up and no sendmail here"


def send_mail(to: str, subject: str, body: str, *,
              settings: Optional[Dict] = None) -> Tuple[bool, str]:
    """One message to one address: ``(sent, error)``. Never raises."""
    smtp = settings if settings is not None else mail_settings()
    try:
        if smtp:
            sender = smtp.get("sender") or smtp.get("user")
            msg = MIMEText(body, "plain", "utf-8")
            msg["Subject"], msg["To"] = subject, to
            msg["From"] = formataddr((smtp.get("sender_name") or "", sender))
            port = int(smtp.get("port") or 587)
            if port == 465:
                server = smtplib.SMTP_SSL(smtp["host"], port, timeout=20)
            else:
                server = smtplib.SMTP(smtp["host"], port, timeout=20)
            with server:
                if port != 465 and smtp.get("starttls", True):
                    server.starttls()
                if smtp.get("user"):
                    server.login(smtp["user"], smtp.get("password", ""))
                server.send_message(msg)
            return True, ""
        program = sendmail_path()
        if not program:
            return False, "no SMTP set up and no sendmail here"
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"], msg["To"] = subject, to
        done = subprocess.run([program, "-t", "-oi"], input=msg.as_bytes(),
                              capture_output=True, timeout=30)
        if done.returncode:
            return False, (done.stderr.decode(errors="replace").strip()
                           or f"sendmail exit {done.returncode}")
        return True, ""
    except Exception as exc:                 # noqa: BLE001 - a message never stops a page
        return False, f"{type(exc).__name__}: {exc}"


def sms_address(contact: Dict[str, str]) -> Optional[str]:
    """``<digits>@<gateway>`` for a contact with a phone (None without one)."""
    c = clean_contact(contact)
    if not c["phone"]:
        return None
    carrier = c["carrier"]
    gateway = carrier if "." in carrier else CARRIER_GATEWAYS.get(carrier or "verizon")
    return f"{c['phone']}@{gateway}" if gateway else None


def deliver(subject: str, body: str, people: Sequence = (), addresses: Sequence[str] = (),
            *, email: bool = True, sms: bool = False,
            send: Optional[Callable[[str, str, str], Tuple[bool, str]]] = None) -> Dict:
    """Mail *people* (their address) and *addresses*; with *sms*, also text
    the ones with a phone — one message per address however often it comes
    up, at most :data:`MAX_RECIPIENTS`. *send* replaces :func:`send_mail`
    (tests). Returns ``{"sent": [...], "failed": [(to, error)], "skipped":
    [...], "dropped": n}``."""
    send = send or (lambda to, s, b: send_mail(to, s, b))
    targets: List[Tuple[str, str]] = []          # (address, who)
    skipped: List[str] = []
    for contact in map(clean_contact, people or []):
        who = label(contact)
        reached = False
        if email and contact["email"]:
            targets.append((contact["email"], who))
            reached = True
        if sms:
            gate = sms_address(contact)
            if gate:
                targets.append((gate, f"{who} (text)"))
                reached = True
        if not reached:
            skipped.append(who)
    for address in addresses or []:
        address = str(address).strip()
        if address:
            targets.append((address, address))
    seen, unique = set(), []
    for address, who in targets:
        if address.lower() not in seen:
            seen.add(address.lower())
            unique.append((address, who))
    dropped = max(0, len(unique) - MAX_RECIPIENTS)
    sent, failed = [], []
    for address, who in unique[:MAX_RECIPIENTS]:
        ok, error = send(address, subject, body)
        (sent.append(who) if ok else failed.append((who, error)))
    return {"sent": sent, "failed": failed, "skipped": skipped, "dropped": dropped}


def summary(outcome: Dict) -> str:
    """One line saying what :func:`deliver` did."""
    parts = []
    if outcome.get("sent"):
        parts.append("sent to " + ", ".join(outcome["sent"]))
    if outcome.get("failed"):
        parts.append("NOT sent to " + "; ".join(f"{w} ({e})" for w, e in outcome["failed"]))
    if outcome.get("skipped"):
        parts.append("no address/phone for " + ", ".join(outcome["skipped"]))
    if outcome.get("dropped"):
        parts.append(f"{outcome['dropped']} more left out (at most {MAX_RECIPIENTS})")
    return "; ".join(parts) or "nobody to tell"


__all__ = ["CARRIER_GATEWAYS", "FIELDS", "SMTP_ENV", "MAX_RECIPIENTS", "clean_contact",
           "load_contacts", "save_contacts", "label", "parse_mentions", "resolve",
           "settings_file", "mail_settings", "sendmail_path", "how_mail_goes",
           "send_mail", "sms_address", "deliver", "summary"]
