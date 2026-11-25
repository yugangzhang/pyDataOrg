import hashlib
import os
import sys
from pathlib import Path

import pytest

from pyDataOrg.web_app import app_cli


def test_main_secure_sets_port_and_security_env(monkeypatch, tmp_path: Path):
    captured = {}

    def fake_launch(port, env=None):
        captured["port"] = port
        captured["env"] = env
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_cli, "_launch_streamlit", fake_launch)
    monkeypatch.setattr(sys, "argv", ["dataorg-gui", "6011", "top-secret"])

    with pytest.raises(SystemExit) as exc:
        app_cli.main_secure()

    assert exc.value.code == 0
    assert captured["port"] == 6011

    env = captured["env"]
    assert env["PYDATAORG_SECURE_MODE"] == "1"
    assert env["PYDATAORG_USER_MODE"] == "1"
    assert env["PYDATAORG_START_DIR"] == str(tmp_path.resolve())
    assert env["PYDATAORG_PASSWORD_HASH"] == hashlib.sha256(
        b"top-secret"
    ).hexdigest()

    allowed_roots = env["PYDATAORG_ALLOWED_ROOTS"].split(os.pathsep)
    assert str(tmp_path.resolve()) in allowed_roots
    assert str(Path.home().resolve()) in allowed_roots


def test_main_secure_rejects_invalid_port(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dataorg-gui", "70000", "pw"])
    with pytest.raises(SystemExit) as exc:
        app_cli.main_secure()
    assert exc.value.code == 2


def test_main_secure_uses_ini_users_without_shared_password(
    monkeypatch, tmp_path: Path
):
    captured = {}

    def fake_launch(port, env=None):
        captured["port"] = port
        captured["env"] = env
        return 0

    config_dir = tmp_path / ".config"
    config_dir.mkdir()
    (config_dir / "pydataorg.conf").write_text(
        """[application]
access_mode = admin
start_dir = {start}

[admin]
username = operator
password_hash = {password}
all_paths = true
""".format(
            start=tmp_path / "configured-start",
            password=hashlib.sha256(b"admin-pass").hexdigest(),
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_cli, "_launch_streamlit", fake_launch)
    monkeypatch.setattr(sys, "argv", ["dataorg-gui", "6012"])

    with pytest.raises(SystemExit) as exc:
        app_cli.main_secure()

    assert exc.value.code == 0
    env = captured["env"]
    assert env["PYDATAORG_CONFIG"] == str(config_dir / "pydataorg.conf")
    assert env["PYDATAORG_START_DIR"] == str(
        (tmp_path / "configured-start").resolve()
    )
    assert "PYDATAORG_PASSWORD_HASH" not in env


def test_main_user_sets_restricted_env(monkeypatch, tmp_path: Path):
    captured = {}

    def fake_launch(port, env=None):
        captured["port"] = port
        captured["env"] = env
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_cli, "_launch_streamlit", fake_launch)

    with pytest.raises(SystemExit) as exc:
        app_cli.main_user()

    assert exc.value.code == 0
    assert captured["port"] == app_cli.DEFAULT_PORT
    assert captured["env"]["PYDATAORG_USER_MODE"] == "1"
    assert captured["env"]["PYDATAORG_START_DIR"] == str(tmp_path.resolve())
    assert captured["env"]["PYDATAORG_ALLOWED_ROOTS"] == str(tmp_path.resolve())


@pytest.mark.parametrize("extra, asked", [([], None), (["--ask"], "1")])
def test_ask_is_on_behind_the_password_only_when_asked(monkeypatch, tmp_path,
                                                        extra, asked):
    captured = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYDATAORG_ASK", raising=False)
    monkeypatch.delenv("PYDATAORG_USERS_FILE", raising=False)
    monkeypatch.setattr(app_cli, "_launch_streamlit",
                        lambda port, env=None: captured.update(env=env) or 0)
    with pytest.raises(SystemExit):
        app_cli.main_secure(["6011", "pw", *extra])
    assert captured["env"].get("PYDATAORG_ASK") == asked
    assert captured["env"]["PYDATAORG_PASSWORD_HASH"]
    assert "PYDATAORG_ASK" not in os.environ
