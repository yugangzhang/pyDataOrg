#!/usr/bin/env python3
"""
Dated snapshots of authored records, and what changed between them.

Sample records are often written somewhere that keeps changing — an
instrument's control repository, a shared folder an operator edits as runs
finish. A project should not read that moving target directly: an analysis
run today and re-run next month would silently see different records. So the
project keeps **snapshots** in its own ``MetaData/`` folder::

    MetaData/Synthesis_dict_MyProj_20261002.py
    MetaData/Synthesis_dict_MyProj_20261007.py     <- the newest one is read
    MetaData/Testing_dict_MyProj_20261007.py

and every analysis ran on a file that still exists, unchanged, next to its
data. An older snapshot can be reopened to see what was known then.

Where the live records come from is a :class:`RecordSource`: a file on disk
(:class:`FileSource`) or a file at a git ref (:class:`GitSource`). Three
steps, each one call::

    source = GitSource("~/Repos/instrument-control", "origin/main",
                       {"synthesis": "records/Synthesis_dict.py"})
    plan = plan_sync("~/Data/MyProj", source, tag="MyProj")   # writes nothing
    print(plan.summary())
    write_snapshots(plan)              # copy the changed records into MetaData/

Nothing here edits the source or fetches from a remote: a git ref is read as
it stands (``git fetch`` there first for the very latest).

A records file may keep part of its records in a module beside it
(``from records.Synthesis_recent import RECENT``). Read from git, such a
module is written into the text in place of its import
(:func:`inline_imports`), so a snapshot stays one file that reads alone.

A snapshot put into ``MetaData/`` by hand may not: the original copied with
its import, or one stage's records under another stage's name. Each stage
reads its newest *sound* snapshot (:func:`current_snapshots`); the others
are passed over, never edited, and :func:`passed_over` says why.
"""

from __future__ import annotations

import ast
import datetime as _dt
import functools
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union,
)

METADATA_DIR = "MetaData"

SNAPSHOT_RE = re.compile(
    r"^(?P<stage>[A-Za-z]+)_dict_(?P<tag>[A-Za-z0-9]+)_(?P<date>\d{8})"
    r"(?:_(?P<n>\d+))?\.py$")


# ---------------------------------------------------------------------------
# Snapshots already in the project
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Snapshot:
    """One dated copy of a stage's records inside ``MetaData/``."""

    path: Path
    stage: str
    tag: str
    date: str          # YYYYMMDD
    n: int = 1         # second snapshot on the same day -> 2

    @property
    def order(self):
        return (self.date, self.n)


def snapshots(root: Union[str, Path],
              metadata_dir: str = METADATA_DIR) -> Dict[str, List[Snapshot]]:
    """Every snapshot in *root*'s ``MetaData/``, oldest first, per stage."""
    folder = Path(root).expanduser() / metadata_dir
    out: Dict[str, List[Snapshot]] = {}
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*.py")):
        match = SNAPSHOT_RE.match(path.name)
        if not match:
            continue
        snap = Snapshot(path=path, stage=match["stage"].lower(),
                        tag=match["tag"], date=match["date"],
                        n=int(match["n"] or 1))
        out.setdefault(snap.stage, []).append(snap)
    for stage in out:
        out[stage].sort(key=lambda s: s.order)
    return out


def _stage_of(name: str) -> str:
    """The stage a dict's name says, when it names a known one."""
    from pyDataOrg.ingest.pydict import STAGE_HINTS

    lowered = name.lower()
    return next((stage for hint, stage in STAGE_HINTS
                 if stage and hint in lowered), "")


@functools.lru_cache(maxsize=64)
def _problem(path: str, stage: str, mtime_ns: int, size: int) -> str:
    try:
        found = read_records(Path(path))
    except Exception as exc:          # records are code: anything can fail
        return f"not readable — {type(exc).__name__}: {exc}"
    said = {_stage_of(name) for name in found}
    if found and "" not in said and stage not in said:
        return (f"not {stage} records — it holds "
                + ", ".join(sorted(found)))
    return ""


def snapshot_problem(snapshot: Snapshot) -> str:
    """Why *snapshot* cannot stand for its stage's records; ``""`` when it can.

    It cannot when it does not run on its own (an import of a module that
    was beside the original), or when every records dict in it names
    another stage (``Synthesis_dict`` in a ``Catalysis_dict_…`` file). Read
    once per version of the file.
    """
    stat = snapshot.path.stat()
    return _problem(str(snapshot.path), snapshot.stage, stat.st_mtime_ns,
                    stat.st_size)


def _newest_sound(found: Sequence[Snapshot]
                  ) -> Tuple[Optional[Snapshot], Dict[Path, str]]:
    """The newest of *found* without a problem, and the newer ones passed
    over with theirs."""
    passed: Dict[Path, str] = {}
    for snap in reversed(found):
        problem = snapshot_problem(snap)
        if not problem:
            return snap, passed
        passed[snap.path] = problem
    return None, passed


def current_snapshots(root: Union[str, Path],
                      metadata_dir: str = METADATA_DIR) -> Dict[str, Snapshot]:
    """The snapshot each stage reads: its newest sound one
    (:func:`snapshot_problem`). A stage with none is left out."""
    out = {}
    for stage, found in snapshots(root, metadata_dir).items():
        snap, _ = _newest_sound(found)
        if snap is not None:
            out[stage] = snap
    return out


def passed_over(root: Union[str, Path],
                metadata_dir: str = METADATA_DIR) -> Dict[Path, str]:
    """``{snapshot: why}`` for every snapshot newer than the one its stage
    reads. Empty when each stage reads its newest."""
    out: Dict[Path, str] = {}
    for found in snapshots(root, metadata_dir).values():
        out.update(_newest_sound(found)[1])
    return out


def latest_snapshots(root: Union[str, Path],
                     metadata_dir: str = METADATA_DIR) -> List[Path]:
    """The snapshot of each stage the project should read: its newest sound
    one (:func:`current_snapshots`; :func:`passed_over` lists the others).

    A ``MetaData/`` holding no dated snapshots at all is an ordinary project,
    and every ``*.py`` in it is returned instead.
    """
    root = Path(root).expanduser()
    if snapshots(root, metadata_dir):
        current = current_snapshots(root, metadata_dir)
        return [current[stage].path for stage in sorted(current)]
    folder = root / metadata_dir
    return sorted(folder.glob("*.py")) if folder.is_dir() else []


def read_records(source: Union[str, Path]) -> Dict[str, Dict[str, dict]]:
    """``{dict_name: {sample_id: record}}`` from a records file or its text.

    Text is written to a scratch file first, because the records are Python
    and executing it is the only faithful way to read it — so only read
    records you would run.
    """
    from pyDataOrg.ingest.pydict import find_sample_dicts

    if isinstance(source, Path) or (isinstance(source, str)
                                    and "\n" not in source
                                    and source.endswith(".py")):
        return find_sample_dicts(Path(source).expanduser())
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "records.py"
        path.write_text(str(source), encoding="utf-8")
        return find_sample_dicts(path)


def _bound(tree: ast.Module) -> set:
    """The names a module's top level binds (not inside a function, class
    or comprehension)."""
    names = set()

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            return
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp,
                             ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in tree.body:
        visit(statement)
    return names


def inline_imports(text: str, fetch: Callable[[str], Optional[str]], *,
                   _seen: Sequence[str] = ()) -> str:
    """*text* with each top-level ``from <module> import <names>`` whose
    module *fetch* finds replaced by that module's own text.

    *fetch* takes the module's path (``"records/Synthesis_recent.py"`` for
    ``records.Synthesis_recent``) and returns its text, or None when it is
    not one of the source's own (``datetime``, ``numpy``): that import is
    left as it is. A module that binds a name the file binds too is refused
    rather than let one overwrite the other.
    """
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    for node in reversed(tree.body):
        if not (isinstance(node, ast.ImportFrom) and node.module and not node.level):
            continue
        path = node.module.replace(".", "/") + ".py"
        if path in _seen:
            raise ValueError(f"{path} imports itself through {' → '.join(_seen)}")
        found = fetch(path)
        if found is None:
            continue
        found = inline_imports(found, fetch, _seen=(*_seen, path))
        inner = ast.parse(found)
        imported = {a.name for a in node.names}
        clash = (_bound(inner) - imported) & _bound(tree)
        if clash:
            raise ValueError(f"cannot write {path} into the records: both bind "
                             + ", ".join(sorted(clash)))
        # A __future__ import is only allowed at the top of a file.
        kept = found.splitlines(keepends=True)
        for statement in reversed(inner.body):
            if isinstance(statement, ast.ImportFrom) and statement.module == "__future__":
                del kept[statement.lineno - 1:statement.end_lineno]
        statement = "".join(lines[node.lineno - 1:node.end_lineno]).strip()
        block = [f"# >>> {path}, written here in place of: {statement}\n",
                 *kept, "" if not kept or kept[-1].endswith("\n") else "\n",
                 *(f"{a.asname} = {a.name}\n" for a in node.names
                   if a.asname and a.asname != a.name),
                 f"# <<< end of {path}\n"]
        lines[node.lineno - 1:node.end_lineno] = block
    return "".join(lines)


# ---------------------------------------------------------------------------
# What changed
# ---------------------------------------------------------------------------

@dataclass
class RecordDiff:
    """How one stage's records differ between two snapshots."""

    stage: str
    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    changed: List[str] = field(default_factory=list)
    unchanged: int = 0

    @property
    def any(self) -> bool:
        return bool(self.added or self.removed or self.changed)

    def summary(self) -> str:
        if not self.any:
            return f"{self.stage}: no change ({self.unchanged} records)"
        parts = []
        for label, ids in (("new", self.added), ("changed", self.changed),
                           ("removed", self.removed)):
            if ids:
                shown = ", ".join(ids[:4]) + (" …" if len(ids) > 4 else "")
                parts.append(f"{len(ids)} {label} ({shown})")
        return f"{self.stage}: " + "; ".join(parts)


def _flat(records: Mapping[str, Mapping[str, dict]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for dict_name, block in records.items():
        for sample_id, record in block.items():
            out[str(sample_id)] = json.dumps(
                {"dict": dict_name, "record": record},
                sort_keys=True, default=str)
    return out


def compare_records(stage: str, old: Mapping, new: Mapping) -> RecordDiff:
    """Sample by sample: which records are new, gone, or edited.

    *old* and *new* are ``{dict_name: {sample_id: record}}``, as
    :func:`read_records` returns.
    """
    before, after = _flat(old), _flat(new)
    diff = RecordDiff(stage=stage)
    diff.added = sorted(set(after) - set(before))
    diff.removed = sorted(set(before) - set(after))
    for key in sorted(set(after) & set(before)):
        if after[key] == before[key]:
            diff.unchanged += 1
        else:
            diff.changed.append(key)
    return diff


# ---------------------------------------------------------------------------
# Where the live records are
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Revision:
    """Which version of the live records was read."""

    source: str
    version: str = ""
    date: str = ""
    note: str = ""

    def describe(self) -> str:
        text = self.source + (f" @ {self.version}" if self.version else "")
        if self.date:
            text += f" ({self.date})"
        return text + (f" — {self.note}" if self.note else "")


class RecordSource:
    """Where a project's live records are: one file per stage.

    Subclasses implement :meth:`text` and :meth:`revision`; :attr:`files`
    is ``{stage: where that stage's records are}``.
    """

    files: Mapping[str, str] = {}

    def stages(self) -> List[str]:
        return list(self.files)

    def text(self, stage: str) -> str:              # pragma: no cover
        raise NotImplementedError

    def revision(self) -> Revision:                 # pragma: no cover
        raise NotImplementedError

    def _check(self, stage: str) -> str:
        if stage not in self.files:
            raise KeyError(f"no records for stage {stage!r}; "
                           f"known: {', '.join(self.files)}")
        return self.files[stage]


class FileSource(RecordSource):
    """Records in files on disk: ``{stage: path}``."""

    def __init__(self, files: Mapping[str, Union[str, Path]]):
        self.files = {stage: str(path) for stage, path in files.items()}

    def text(self, stage: str) -> str:
        return Path(self._check(stage)).expanduser().read_text(encoding="utf-8")

    def revision(self) -> Revision:
        times = [Path(p).expanduser().stat().st_mtime
                 for p in self.files.values() if Path(p).expanduser().exists()]
        newest = (_dt.datetime.fromtimestamp(max(times)).strftime("%Y-%m-%d %H:%M")
                  if times else "")
        return Revision(source="files", date=newest)


class GitSource(RecordSource):
    """Records in a git repository at a ref: ``{stage: path in the repo}``.

    Read with ``git show <ref>:<path>`` — the working tree is never touched,
    so the ref can be a remote-tracking branch nobody has checked out. A
    module of the repository the records import from is written into their
    text (:func:`inline_imports`), as it stands at the same ref.
    """

    def __init__(self, repo: Union[str, Path], ref: str,
                 files: Mapping[str, str]):
        self.repo = Path(repo).expanduser()
        self.ref = ref
        self.files = dict(files)
        self._tree: Optional[set] = None

    def _git(self, *args: str) -> str:
        try:
            done = subprocess.run(["git", "-C", str(self.repo), *args],
                                  check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:                # pragma: no cover
            raise RuntimeError("git is not installed") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"git {' '.join(args)} failed in {self.repo.name}: "
                f"{exc.stderr.strip() or exc}") from exc
        return done.stdout

    def text(self, stage: str) -> str:
        return inline_imports(self._git("show", f"{self.ref}:{self._check(stage)}"),
                              self._module)

    def _module(self, path: str) -> Optional[str]:
        """The text of *path* at the ref, None when the ref has no such file."""
        if self._tree is None:
            self._tree = set(self._git("ls-tree", "-r", "--name-only",
                                       self.ref).splitlines())
        return self._git("show", f"{self.ref}:{path}") if path in self._tree else None

    def revision(self) -> Revision:
        line = self._git("log", "-1", "--format=%h%x1f%ci%x1f%s",
                         self.ref).strip()
        commit, date, subject = (line.split("\x1f") + ["", "", ""])[:3]
        return Revision(source=f"{self.repo.name} {self.ref}", version=commit,
                        date=date[:16], note=subject)


# ---------------------------------------------------------------------------
# Planning and writing a sync
# ---------------------------------------------------------------------------

@dataclass
class SyncPlan:
    """What :func:`write_snapshots` would do. Building one writes nothing."""

    root: Path
    revision: Revision
    texts: Dict[str, str]
    diffs: Dict[str, RecordDiff]
    current: Dict[str, Optional[Path]]
    targets: Dict[str, Path]
    origins: Dict[str, str] = field(default_factory=dict)
    #: ``{snapshot: why}``: newer snapshots the comparison passed over.
    passed: Dict[Path, str] = field(default_factory=dict)

    @property
    def needed(self) -> bool:
        return any(d.any for d in self.diffs.values())

    def summary(self) -> str:
        lines = [f"live records: {self.revision.describe()}"]
        for stage, diff in self.diffs.items():
            current = self.current.get(stage)
            lines.append(f"  {diff.summary()}"
                         + (f"   [now: {current.name}]" if current else
                            "   [no snapshot yet]"))
        for path, why in self.passed.items():
            lines.append(f"  passed over {path.name}: {why}")
        if self.needed:
            lines.append("  would write: " + ", ".join(
                p.name for s, p in self.targets.items() if self.diffs[s].any))
        else:
            lines.append("  the project is up to date")
        return "\n".join(lines)


def snapshot_path(root: Union[str, Path], stage: str, tag: str, date: str,
                  metadata_dir: str = METADATA_DIR) -> Path:
    """``MetaData/<Stage>_dict_<tag>_<date>.py``, or ``…_2.py`` if taken."""
    folder = Path(root).expanduser() / metadata_dir
    stem = f"{stage.capitalize()}_dict_{tag}_{date}"
    path = folder / f"{stem}.py"
    n = 2
    while path.exists():
        path = folder / f"{stem}_{n}.py"
        n += 1
    return path


def plan_sync(root: Union[str, Path], source: RecordSource, *, tag: str,
              stages: Sequence[str] = (), today: Optional[str] = None,
              metadata_dir: str = METADATA_DIR) -> SyncPlan:
    """Compare *source*'s records with the snapshot each stage reads (its
    newest sound one: :func:`current_snapshots`)."""
    if not re.fullmatch(r"[A-Za-z0-9]+", tag):
        raise ValueError(f"tag {tag!r}: letters and digits only")
    root = Path(root).expanduser()
    revision = source.revision()
    date = today or _dt.date.today().strftime("%Y%m%d")
    existing = snapshots(root, metadata_dir)

    texts, diffs, current, targets, origins, passed = {}, {}, {}, {}, {}, {}
    for stage in stages or source.stages():
        text = source.text(stage)
        latest, skipped = _newest_sound(existing.get(stage, []))
        passed.update(skipped)
        old = read_records(latest.path) if latest else {}
        diffs[stage] = compare_records(stage, old, read_records(text))
        texts[stage] = text
        current[stage] = latest.path if latest else None
        targets[stage] = snapshot_path(root, stage, tag, date, metadata_dir)
        origins[stage] = source.files.get(stage, "")
    return SyncPlan(root=root, revision=revision, texts=texts, diffs=diffs,
                    current=current, targets=targets, origins=origins,
                    passed=passed)


def write_snapshots(plan: SyncPlan, *, force: bool = False) -> List[Path]:
    """Write a new snapshot for every stage whose records changed.

    Existing snapshots are never overwritten; a second one on the same day
    gets a ``_2`` suffix. Returns the files written (none when up to date).
    """
    written = []
    for stage, text in plan.texts.items():
        if not (force or plan.diffs[stage].any):
            continue
        target = plan.targets[stage]
        target.parent.mkdir(parents=True, exist_ok=True)
        origin = Path(plan.origins.get(stage, "")).name or stage
        header = (
            f"# Snapshot of {origin}\n"
            f"# {plan.revision.describe()}\n"
            f"# Written by pyDataOrg.snapshots on "
            f"{_dt.date.today().isoformat()}. Do not edit; take a new "
            f"snapshot instead.\n")
        target.write_text(header + text, encoding="utf-8")
        written.append(target)
    return written


__all__ = [
    "METADATA_DIR", "SNAPSHOT_RE", "Snapshot", "snapshots", "latest_snapshots",
    "current_snapshots", "passed_over", "snapshot_problem",
    "read_records", "inline_imports", "RecordDiff", "compare_records",
    "Revision", "RecordSource", "FileSource", "GitSource",
    "SyncPlan", "snapshot_path", "plan_sync", "write_snapshots",
]
