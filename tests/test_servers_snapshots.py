"""Machines (servers) and dated record snapshots."""

import subprocess

import pytest

from pyDataOrg import servers
from pyDataOrg.snapshots import (
    FileSource, GitSource, compare_records, current_snapshots, inline_imports,
    latest_snapshots, passed_over, plan_sync, read_records, snapshots,
    write_snapshots,
)


# ---------------------------------------------------------------------------
# servers
# ---------------------------------------------------------------------------

def test_a_server_swaps_the_longest_matching_prefix():
    here = servers.Server("ws", {"/instrument": "/mnt/i",
                                 "/instrument/share": "/mnt/share"})
    assert here.local("/instrument/share/a/*.csv") == "/mnt/share/a/*.csv"
    assert here.local("/instrument/b.dat") == "/mnt/i/b.dat"
    assert here.local("/instrumental/b.dat") == "/instrumental/b.dat"
    assert here.local("/elsewhere/x") == "/elsewhere/x"


def test_aliases_leave_out_prefixes_that_do_not_move():
    here = servers.Server("ws", {"/a": "/a/", "/b": "/mnt/b"})
    assert here.aliases() == {"/b": "/mnt/b"}


def test_auto_picks_the_mounted_server(tmp_path, monkeypatch):
    monkeypatch.setattr(servers, "SERVERS",
                        {servers.RECORDED: servers.SERVERS[servers.RECORDED]})
    servers.register_server(servers.Server("gone", {"/x": "/no/such/place"}))
    servers.register_server(servers.Server("here", {"/x": str(tmp_path)}))
    assert servers.server("auto").name == "here"
    assert servers.server().name == servers.RECORDED
    with pytest.raises(KeyError, match="unknown server"):
        servers.server("nope")
    with pytest.raises(ValueError, match="reserved"):
        servers.register_server(servers.Server("auto"))


def test_an_organizer_on_a_server_resolves_recorded_paths(tmp_path, monkeypatch):
    from pyDataOrg import Organizer

    monkeypatch.setattr(servers, "SERVERS", dict(servers.SERVERS))
    mount = tmp_path / "mnt" / "spectra"
    (mount / "S1").mkdir(parents=True)
    (mount / "S1" / "a.csv").write_text("x,y\n1,2\n")
    servers.register_server(servers.Server(
        "ws", {"/instrument/share/spectra": str(mount)}))

    org = Organizer(tmp_path / "org.json", server="ws")
    assert org.local("/instrument/share/spectra/S1/a.csv") == \
        str(mount / "S1" / "a.csv")
    org.add_sample("S1")
    m = org.link("S1", "uvvis", "/instrument/share/spectra/S1/a.csv",
                 check=False)
    assert m.resolve(org.resolver) == [mount / "S1" / "a.csv"]


# ---------------------------------------------------------------------------
# snapshots
# ---------------------------------------------------------------------------

RECORDS_V1 = '''Synthesis_dict = {
    "S1": {"sample_id": "S1", "T_C": 90},
    "S2": {"sample_id": "S2", "T_C": 95},
}
'''
RECORDS_V2 = '''Synthesis_dict = {
    "S1": {"sample_id": "S1", "T_C": 91},
    "S3": {"sample_id": "S3", "T_C": 85},
}
'''


def test_compare_records_finds_new_changed_and_removed():
    old = read_records(RECORDS_V1)
    new = read_records(RECORDS_V2)
    diff = compare_records("synthesis", old, new)
    assert (diff.added, diff.changed, diff.removed) == (["S3"], ["S1"], ["S2"])
    assert diff.any and "1 new" in diff.summary()
    same = compare_records("synthesis", old, old)
    assert not same.any and same.unchanged == 2


def test_a_file_source_syncs_into_dated_snapshots(tmp_path):
    live = tmp_path / "live" / "Synthesis_dict.py"
    live.parent.mkdir()
    live.write_text(RECORDS_V1)
    project = tmp_path / "P"
    source = FileSource({"synthesis": live})

    plan = plan_sync(project, source, tag="Demo", today="20260101")
    assert plan.needed and not (project / "MetaData").exists()   # wrote nothing
    written = write_snapshots(plan)
    assert [p.name for p in written] == ["Synthesis_dict_Demo_20260101.py"]

    again = plan_sync(project, source, tag="Demo", today="20260101")
    assert not again.needed and write_snapshots(again) == []

    live.write_text(RECORDS_V2)
    later = plan_sync(project, source, tag="Demo", today="20260101")
    assert later.diffs["synthesis"].added == ["S3"]
    second = write_snapshots(later)[0]
    assert second.name == "Synthesis_dict_Demo_20260101_2.py"   # same day
    assert latest_snapshots(project) == [second]
    assert [s.n for s in snapshots(project)["synthesis"]] == [1, 2]
    assert set(read_records(second)["Synthesis_dict"]) == {"S1", "S3"}


def test_latest_snapshots_of_an_ordinary_project_is_every_dict(tmp_path):
    (tmp_path / "MetaData").mkdir()
    (tmp_path / "MetaData" / "Synthesis_dict.py").write_text(RECORDS_V1)
    assert [p.name for p in latest_snapshots(tmp_path)] == ["Synthesis_dict.py"]


def test_a_snapshot_that_does_not_stand_alone_is_passed_over(tmp_path):
    """One copied by hand with its import, one stage's records under another
    stage's name: the newest sound snapshot is read; nothing is edited."""
    live = tmp_path / "live" / "Synthesis_dict.py"
    live.parent.mkdir()
    live.write_text(RECORDS_V1)
    source = FileSource({"synthesis": live})
    first = write_snapshots(plan_sync(tmp_path, source, tag="Demo",
                                      today="20260101"))[0]
    folder = tmp_path / "MetaData"
    (folder / "Testing_dict_Demo_20260101.py").write_text(
        RECORDS_V1.replace("Synthesis_dict", "Testing_dict"))
    copied = folder / "Synthesis_dict_Demo_20260105.py"
    copied.write_text(RECORDS_V2 + "from records.recent import RECENT\n")
    misnamed = folder / "Testing_dict_Demo_20260106.py"
    misnamed.write_text(RECORDS_V2)

    assert latest_snapshots(tmp_path) == [first,
                                          folder / "Testing_dict_Demo_20260101.py"]
    assert {s: snap.path for s, snap in current_snapshots(tmp_path).items()} == \
        {"synthesis": first, "testing": folder / "Testing_dict_Demo_20260101.py"}
    why = passed_over(tmp_path)
    assert set(why) == {copied, misnamed}
    assert "ModuleNotFoundError" in why[copied]
    assert why[misnamed] == "not testing records — it holds Synthesis_dict"

    plan = plan_sync(tmp_path, source, tag="Demo", today="20260107")
    assert not plan.needed and plan.current["synthesis"] == first
    assert f"passed over {copied.name}" in plan.summary()
    assert copied.read_text().endswith("import RECENT\n")       # left as it is


def test_a_tag_must_be_plain(tmp_path):
    with pytest.raises(ValueError, match="letters and digits"):
        plan_sync(tmp_path, FileSource({}), tag="my-proj")


def test_a_git_source_reads_a_ref_without_touching_the_tree(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True,
                       capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.org")
    git("config", "user.name", "t")
    (repo / "records").mkdir()
    (repo / "records" / "Synthesis_dict.py").write_text(RECORDS_V1)
    git("add", ".")
    git("commit", "-q", "-m", "first records")
    (repo / "records" / "Synthesis_dict.py").write_text("broken = ")  # unstaged

    source = GitSource(repo, "HEAD", {"synthesis": "records/Synthesis_dict.py"})
    assert "first records" in source.revision().describe()
    plan = plan_sync(tmp_path / "P", source, tag="G", today="20260102")
    assert plan.diffs["synthesis"].added == ["S1", "S2"]
    with pytest.raises(KeyError, match="no records for stage"):
        source.text("testing")


def test_records_kept_partly_in_a_module_beside_them_snapshot_as_one_file(tmp_path):
    repo = tmp_path / "repo"
    (repo / "records").mkdir(parents=True)

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True,
                       capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.org")
    git("config", "user.name", "t")
    (repo / "records" / "Synthesis_dict.py").write_text(
        "import json\n" + RECORDS_V1
        + "from records.recent import RECENT as _recent\n"
          "Synthesis_dict.update(_recent)\n")
    (repo / "records" / "recent.py").write_text(
        "from __future__ import annotations\n"
        'RECENT = {"S3": {"sample_id": "S3", "T_C": 85}}')
    git("add", ".")
    git("commit", "-q", "-m", "records in two files")

    source = GitSource(repo, "HEAD", {"synthesis": "records/Synthesis_dict.py"})
    text = source.text("synthesis")
    assert "from records.recent" not in text.replace("in place of: from", "")
    assert "import json" in text and "__future__" not in text
    assert sorted(read_records(text)["Synthesis_dict"]) == ["S1", "S2", "S3"]
    plan = plan_sync(tmp_path / "P", source, tag="G", today="20260102")
    snapshot = write_snapshots(plan)[0]
    assert sorted(read_records(snapshot)["Synthesis_dict"]) == ["S1", "S2", "S3"]


def test_a_module_that_would_overwrite_the_records_names_is_refused():
    def fetch(path):
        return "Synthesis_dict = {}\nRECENT = {}\n" if path == "records/recent.py" else None

    text = RECORDS_V1 + "from records.recent import RECENT\n"
    with pytest.raises(ValueError, match="both bind Synthesis_dict"):
        inline_imports(text, fetch)
    assert inline_imports("from datetime import date\n", fetch) == \
        "from datetime import date\n"
