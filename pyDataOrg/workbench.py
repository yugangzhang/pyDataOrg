#!/usr/bin/env python3
"""
Workbench – the one object a notebook (or a GUI page) needs.

The library underneath is deliberately explicit: a :class:`Project` holds
samples, a :class:`PathResolver` maps recorded paths onto this machine, and an
analysis takes a measurement plus a resolver. That is the right shape for code
that has to be composed, and the wrong shape to type forty times in a notebook.

:class:`Workbench` binds them together and adds the one piece of state an
interactive session always grows anyway — the **basket**, the current selection
of samples that every subsequent call defaults to:

>>> wb = open_project("/data/MyProject")               # doctest: +SKIP
>>> wb.filter("`synthesis.conditions.temperature_C` >= 5")
>>> wb.batch("peak_fit", modality="uvvis")   # only the basket      # doctest: +SKIP
>>> result = wb.run("peak_fit", "Sample000001", modality="uvvis")  # +SKIP
>>> wb.plot_fit(result)                                             # +SKIP

Nothing here is required: every method is a thin call onto the library objects,
which stay reachable as ``wb.project`` and ``wb.resolver``. The GUI uses the
same class, so a page and a notebook cannot drift apart in behaviour.

Analysing and drawing are always **two calls**: ``run``/``fit``/``segment``
return a result and draw nothing; every ``plot*`` method draws a result, or a
measurement as it is, and analyses nothing. Every ``plot*`` takes ``ax=``
(``fig=`` with ``engine="interactive"``) and returns what it drew on.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from pyDataOrg import analysis as _analysis
from pyDataOrg.core import modality as _modality
from pyDataOrg.core.pathmap import display_path, is_relative
from pyDataOrg.core.project import Project
from pyDataOrg.core.schema import Measurement, Sample


def open_project(root: Union[str, Path], *,
                 aliases: Optional[Dict[str, Union[str, Sequence[str]]]] = None,
                 ingest: Union[bool, Sequence[Union[str, Path]]] = True,
                 attach: bool = True,
                 metadata_dir: str = "MetaData",
                 save: bool = False) -> "Workbench":
    """Open a project and get it ready to use in one call.

    Parameters
    ----------
    root : path
        Project directory.
    aliases : dict, optional
        ``{recorded_prefix: local_path_or_list}``. Added before ingest so the
        availability report is meaningful straight away.
    ingest : bool or sequence
        True ingests every ``*.py`` in *metadata_dir*; pass an explicit list of
        files to control the order; False skips ingest (an already-saved
        project reloads from its own store).
    attach : bool
        Also link ``<Modality>Data/<SampleID>/`` folders.
    save : bool
        Write the store afterwards. Off by default — a first look should not
        leave files behind in someone's data directory.

    Notes
    -----
    A path to a ``.json`` file opens that file as an :class:`Organizer`
    instead, so one call handles both shapes a project can take — a directory
    with a hidden store, or a single document naming data that lives
    elsewhere.
    """
    target = Path(root).expanduser()
    if target.suffix.lower() == ".json":
        organizer = Organizer(target, aliases=aliases)
        if save:
            organizer.save()
        return organizer

    project = Project(root)

    for prefix, candidates in (aliases or {}).items():
        project.add_alias(prefix, candidates)

    if ingest is True:
        folder = project.root / metadata_dir
        sources = sorted(folder.glob("*.py")) if folder.is_dir() else []
    elif ingest:
        sources = [Path(s) for s in ingest]
    else:
        sources = []

    for source in sources:
        project.ingest(source)

    if attach:
        project.attach_folders()
    if save:
        project.save()

    return Workbench(project)


def new_organizer(root: Union[str, Path], name: str = "", *,
                  aliases: Optional[Dict[str, Union[str, Sequence[str]]]] = None,
                  ) -> "Workbench":
    """Start an empty organiser at *root*, to be filled by linking.

    :func:`open_project` is for a project that already exists on disk — a
    ``MetaData/`` folder to ingest, data laid out underneath it to attach.
    This is for the other case, which is at least as common: the data is
    already somewhere, scattered across mounts that are not going to change,
    and what is missing is the thing that knows where it all is.

    *root* is only where the store is written (``.pydataorg/``); none of
    the data has to live there, or anywhere near it.

    >>> wb = new_organizer("~/Repos/OrgDemo/DemoStudy")                     # doctest: +SKIP
    >>> wb.link("S05", "uvvis", "/mnt/specs/S05/*.csv")  # doctest: +SKIP
    >>> wb.link("S05", "tem", "/mnt/scope/session17/")      # doctest: +SKIP
    >>> wb.set_params("S05", au_fraction=0.55)              # doctest: +SKIP
    >>> wb.plot("S05", "uvvis")                             # doctest: +SKIP
    >>> wb.save()                                              # doctest: +SKIP
    """
    project = Project(root, name=name)
    for prefix, candidates in (aliases or {}).items():
        project.add_alias(prefix, candidates)
    return Workbench(project)


class Workbench:
    """A project, a selection, and the analyses that run over them."""

    def __init__(self, project: Project, basket: Sequence[str] = ()):
        self.project = project
        self._basket: List[str] = list(basket)

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------

    @property
    def resolver(self):
        return self.project.resolver

    @property
    def basket(self) -> List[str]:
        """The current selection; empty means "every sample"."""
        return list(self._basket)

    @property
    def active(self) -> List[str]:
        """Sample ids the next call will act on."""
        return self._basket or self.project.sample_ids()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        chosen = f"{len(self._basket)} selected" if self._basket else "all"
        return (f"<Workbench {self.project.config.name!r}: "
                f"{len(self.project)} samples, {chosen}>")

    def summary(self) -> str:
        return self.project.summary()

    def save(self) -> Path:
        return self.project.save()

    def merge(self, other, *, copy_to: Union[str, Path, None] = None,
              copy: Sequence[str] = ("fit",), samples: Sequence[str] = ()):
        """Fold what *other* (an organiser file, a workbench or a project)
        holds and this one does not into this one; this one wins where they
        differ — :func:`pyDataOrg.core.merge.merge_projects`. *other* is
        never changed; nothing is saved. Returns the table of what was
        added, what clashed and what could not be read.

        >>> wb.merge("../Coworker/organizer.json", copy_to="Results")  # doctest: +SKIP
        """
        from pyDataOrg.core.merge import merge_projects

        if isinstance(other, (str, Path)):
            other = Organizer(Path(other).expanduser())
        project = getattr(other, "project", other)
        return merge_projects(self.project, project, copy_to=copy_to,
                              copy=copy, samples=samples)

    # ------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------

    def ids(self, query: str = "", **equals) -> List[str]:
        """The sample ids in play, without changing the selection.

        ``wb.ids()`` is the basket (or everything, if none is set);
        ``wb.ids("`synthesis.temperature_C` > 90")`` answers a question
        without committing to it, which :meth:`filter` would.
        """
        if not query and not equals:
            return list(self.active)

        frame = self.project.to_dataframe()
        if query:
            frame = frame.query(query)
        for column, value in equals.items():
            frame = frame[frame[column] == value]
        chosen = [str(s) for s in frame["sample_id"]]
        if self._basket:
            keep = set(self._basket)
            chosen = [s for s in chosen if s in keep]
        return chosen

    def table(self, level: str = "sample", all_samples: bool = False,
              sample_ids: Sequence[str] = ()):
        """The flat table, restricted to the basket unless told otherwise.

        *sample_ids* overrides both, which is how a comparison over an
        explicit list is built without disturbing the current selection.
        """
        ids = tuple(sample_ids) if sample_ids else (
            () if all_samples else self._basket)
        return self.project.to_dataframe(level=level, sample_ids=ids)

    def columns(self, contains: str = "") -> List[str]:
        """Column names of the sample table, optionally filtered.

        The table is wide — a few hundred columns for a campaign with rich
        metadata — so this is how you find the one you want.
        """
        frame = self.project.to_dataframe()
        names = list(frame.columns)
        if contains:
            needle = contains.lower()
            names = [c for c in names if needle in c.lower()]
        return names

    def filter(self, query: str = "", **equals) -> List[str]:
        """Select samples and make them the basket.

        *query* is a pandas expression over the flat table; column names with
        dots need backticks::

            wb.filter("`synthesis.conditions.temperature_C` >= 5")
            wb.filter("`catalysis.status` == 'done' and `has.tem`")

        Keyword arguments are exact matches, which is easier for one column.
        """
        frame = self.project.to_dataframe()
        if query:
            frame = frame.query(query)
        for column, value in equals.items():
            frame = frame[frame[column] == value]

        self._basket = [str(s) for s in frame["sample_id"]]
        return self.basket

    def select(self, sample_ids: Iterable[str]) -> List[str]:
        """Set the basket explicitly."""
        known = set(self.project.sample_ids())
        chosen = [str(s) for s in sample_ids]
        missing = [s for s in chosen if s not in known]
        if missing:
            raise KeyError(f"unknown samples: {', '.join(missing)}")
        self._basket = chosen
        return self.basket

    def clear(self) -> "Workbench":
        """Drop the selection; subsequent calls act on every sample."""
        self._basket = []
        return self

    # ------------------------------------------------------------------
    # measurements
    # ------------------------------------------------------------------

    def samples(self) -> List[Sample]:
        return [self.project.get_sample(s) for s in self.active]

    def measurements(self, modality: str = "", stage: str = "",
                     group: str = "") -> List[Measurement]:
        return self.project.measurements(modality=modality, stage=stage,
                                         group=group, sample_ids=self.active)

    def measurement(self, sample_id: str, modality: str = "", stage: str = "",
                    role: str = "") -> Measurement:
        """Exactly one measurement, or an error naming the candidates."""
        sample = self.project.get_sample(sample_id)
        if sample is None:
            raise KeyError(f"unknown sample {sample_id!r}")

        found = sample.get_measurements(modality=modality, stage=stage,
                                        role=role)
        if not found:
            available = ", ".join(m.measurement_id for m in sample.measurements)
            raise KeyError(
                f"{sample_id} has no measurement matching "
                f"modality={modality!r} stage={stage!r}; it has: {available}"
            )
        if len(found) > 1:
            raise KeyError(
                f"{sample_id} has {len(found)} matching measurements: "
                f"{', '.join(m.measurement_id for m in found)}. "
                f"Narrow with stage= or role=."
            )
        return found[0]

    def available(self) -> Dict[str, Any]:
        """How much of the selection's data is readable on this machine."""
        return self.project.availability()

    def __getitem__(self, sample_id: str) -> Sample:
        """``wb["S05"]`` — the sample record itself."""
        sample = self.project.get_sample(str(sample_id))
        if sample is None:
            raise KeyError(f"unknown sample {sample_id!r}")
        return sample

    def metadata(self, sample_id: str, stage: str = "") -> Dict[str, Any]:
        """What was recorded about how a sample was made or measured.

        The whole authored record of one stage — what ``ingest`` read from
        the source dictionary, or what ``set_params`` wrote — or, with no
        *stage*, ``{stage: record}`` for every stage the sample has::

            org.metadata("S01")                        # {"synthesis": {...}, ...}
            org.metadata("S01", "synthesis")["temperature_C"]

        A copy: editing it changes nothing in the organiser (that is
        :meth:`set_params`). A measurement's own record — the instrument
        settings, the file pattern — is ``measurement(...).meta``.
        """
        import copy

        sample = self[sample_id]
        if not stage:
            return {name: copy.deepcopy(record.params)
                    for name, record in sample.stages.items()}
        record = sample.stage(stage)
        if record is None:
            raise KeyError(f"{sample_id} has no stage {stage!r}; it has: "
                           f"{', '.join(sample.stages) or 'none'}")
        return copy.deepcopy(record.params)

    # ------------------------------------------------------------------
    # building: linking data in, wherever it lives
    # ------------------------------------------------------------------

    def link(self, sample_id: str, modality: str, source, **kwargs) -> Measurement:
        """Attach data to a sample wherever it lives.

        *source* is a glob (kept live and re-expanded at read time), a
        directory (listed now), or a path or list of paths. The mount it sits
        on is recorded as a project alias, so the store moves to another
        machine by editing one line rather than every record.

        >>> wb.link("S05", "uvvis", "/mnt/specs/S05/*.csv",
        ...         stage="synthesis", instrument="HR4000")   # doctest: +SKIP

        See :func:`pyDataOrg.core.linking.link` for every option.
        """
        return self.project.link(sample_id, modality, source, **kwargs)

    def link_folder(self, sample_id: str, modality: str, folder,
                    **kwargs) -> Measurement:
        """Link a folder as a **live** glob rather than a snapshot listing.

        The right choice while an experiment is still running: frames written
        after the link appear the next time the measurement is read.
        """
        return self.project.link_folder(sample_id, modality, folder, **kwargs)

    def link_many(self, mapping, **defaults) -> List[Measurement]:
        """Link a whole campaign from ``{sample_id: {modality: source}}``."""
        return self.project.link_many(mapping, **defaults)

    def link_table(self, rows, **defaults) -> List[Measurement]:
        """Link from a DataFrame, a CSV, or a list of dicts.

        A spreadsheet kept by whoever ran the instrument is an ingest format,
        with no adapter to write for it.
        """
        return self.project.link_table(rows, **defaults)

    def links_table(self, all_samples: bool = False):
        """Every link as a table — the export half of ``link_table``.

        A spreadsheet is a better editor than a form: export the links, fix
        the forty rows where the instrument wrote the sample id with a
        different separator, and feed the file back to :meth:`link_table`.
        """
        import pandas as pd

        ids = () if all_samples else self._basket
        return pd.DataFrame(self.project.links_table(sample_ids=ids))

    def unlink(self, sample_id: str, modality: str = "", stage: str = "",
               role: str = "") -> List[str]:
        """Drop matching measurements; returns the ids removed."""
        return self.project.unlink(sample_id, modality=modality, stage=stage,
                                   role=role)

    def add_sample(self, sample_id: str, **params) -> Sample:
        """Create a sample, with or without any data yet.

        A synthesis that failed has no files and is still a result: leaving it
        out biases every comparison drawn afterwards.
        """
        sample = self.project.add_sample(str(sample_id))
        if params:
            self.set_params(sample_id, **params)
        return sample

    def remove_sample(self, sample_id: str) -> bool:
        """Forget a sample and its links. No file is touched."""
        removed = self.project.remove_sample(sample_id)
        self._basket = [s for s in self._basket if s != sample_id]
        return removed

    def set_params(self, sample_id: str, stage: str = "synthesis", **fields):
        """Record the conditions a sample was made or measured under.

        Linking gives an organiser files; this gives it something to filter
        on. ``wb.set_params("S05", au_fraction=0.55)`` becomes the column
        ``synthesis.au_fraction``.
        """
        return self.project.set_params(sample_id, stage=stage, **fields)

    # ------------------------------------------------------------------
    # looking at the organiser itself
    # ------------------------------------------------------------------

    def tree(self, depth: int = 2, limit: int = 8, address: str = "") -> str:
        """Walk the organiser one layer at a time — structure, not data.

        ``wb.tree()`` describes what is in the session **now**, not what was
        last saved. That distinction matters more than it sounds: walking the
        file on disk would quietly show the state before your last twenty
        links and look entirely correct.

        Pass *address* to descend inside it (``"samples/0"``), or to point
        somewhere else entirely — a data folder, an HDF5 group, a metadata
        module — in which case that address is walked as given.
        """
        import json
        import tempfile

        from pyDataOrg import structure

        if address and "::" in address:
            return structure.tree(address, depth=depth, limit=limit)

        payload = {
            "project": self.project.config.to_dict(),
            "samples": [s.to_dict() for s in self.project.sorted_samples()],
        }
        # Serialising to a scratch file is what lets the same walker handle a
        # live organiser and a saved one; the user's own store is untouched.
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=f"-{Path(self.project.store_path).name}",
            delete=False, encoding="utf-8")
        try:
            json.dump(payload, handle, indent=2, default=str)
            handle.close()
            target = f"{handle.name}::{address}" if address else handle.name
            text = structure.tree(target, depth=depth, limit=limit)
        finally:
            Path(handle.name).unlink(missing_ok=True)

        # The scratch name is an implementation detail; show the real one.
        return text.replace(Path(handle.name).name,
                            Path(self.project.store_path).name, 1)

    def overview(self) -> Dict[str, Any]:
        """What this organiser contains, in one dict.

        Four questions a session opens with — how many samples, what was done
        to them, which techniques are present, and what has been analysed —
        answered without touching the data. :meth:`describe` prints it.
        """
        samples = self.project.sorted_samples()
        stages: Dict[str, int] = {}
        for sample in samples:
            for stage_id in sample.stages:
                stages[stage_id] = stages.get(stage_id, 0) + 1

        by_group: Dict[str, List[str]] = {}
        for key in self.project.modalities():
            spec = _modality.get(key)
            if key == "fit":
                continue
            by_group.setdefault(spec.group if spec else "curve", []).append(key)

        analyses: Dict[str, int] = {}
        for measurement in self.project.measurements(modality="fit"):
            name = measurement.meta.get("analysis") or measurement.role or "?"
            source = measurement.meta.get("source_modality", "")
            label = f"{name} ({source})" if source else name
            analyses[label] = analyses.get(label, 0) + 1

        derived = sorted({name for s in samples for name in s.derived})
        report = self.project.availability()

        return {
            "name": self.project.config.name,
            "store": str(self.project.store_path),
            "n_samples": len(samples),
            "sample_ids": [s.sample_id for s in samples],
            "stages": stages,
            "modalities": by_group,
            "n_measurements": report["n_measurements"],
            "n_readable": report["n_available"],
            "n_unresolved": report["n_unresolved"],
            "analyses": analyses,
            "derived_columns": derived,
            "selected": list(self._basket),
        }

    def describe(self) -> str:
        """A printable :meth:`overview` — the first cell of a session."""
        info = self.overview()
        lines = [f"{info['name']}  ({display_path(info['store'])})",
                 f"  samples       {info['n_samples']}"]

        shown = info["sample_ids"][:8]
        tail = ("  … +%d more" % (info["n_samples"] - len(shown))
                if info["n_samples"] > len(shown) else "")
        lines.append(f"                {', '.join(shown)}{tail}")

        if info["stages"]:
            lines.append("  stages        " + ", ".join(
                f"{k} ({v})" for k, v in sorted(info["stages"].items())))

        for group, keys in info["modalities"].items():
            label = _modality.GROUP_LABELS.get(group, group)
            lines.append(f"  {label:<13} {', '.join(keys)}")

        lines.append(f"  measurements  {info['n_measurements']} "
                     f"({info['n_readable']} readable here, "
                     f"{info['n_unresolved']} not mounted)")
        if info["analyses"]:
            lines.append("  stored fits   " + ", ".join(
                f"{k} ({v})" for k, v in sorted(info["analyses"].items())))
        if info["derived_columns"]:
            columns = info["derived_columns"]
            lines.append(f"  derived       {len(columns)}: "
                         + ", ".join(columns[:4])
                         + (" …" if len(columns) > 4 else ""))
        if info["selected"]:
            lines.append(f"  selected      {len(info['selected'])} samples")

        text = "\n".join(lines)
        print(text)
        return text

    def subset(self, sample_ids: Sequence[str] = (), query: str = "",
               name: str = "", path: Union[str, Path, None] = None,
               **equals) -> "Workbench":
        """A new organiser holding only the samples named.

        Takes an explicit list, a query, or both::

            plate = org.subset(["S01", "S03", "S07"], name="plate_A")
            hot   = org.subset(query="`synthesis.temperature_C` >= 100")

        The samples are **deep-copied**, so analysing the subset cannot write
        derived values back into the parent by accident — the one thing a
        shared view would get wrong. Path aliases come along, so the data
        still resolves.

        **Nothing is written** until you call ``save()`` on the result; the
        store path is only where it *would* go.
        """
        import copy

        chosen = list(sample_ids) if sample_ids else []
        if query or equals:
            found = self.ids(query, **equals)
            chosen = [s for s in chosen if s in set(found)] if chosen else found
        if not chosen:
            chosen = list(self.active)

        known = set(self.project.sample_ids())
        missing = [s for s in chosen if s not in known]
        if missing:
            raise KeyError(f"unknown samples: {', '.join(missing)}")

        store = Path(self.project.store_path)
        if path is None:
            tag = name or "subset"
            path = store.with_name(f"{store.stem}__{tag}.json")

        child = Organizer(path, name=name or f"{self.project.config.name}"
                                             f" ({len(chosen)} samples)")
        child.project.config.path_aliases = list(self.project.config.path_aliases)
        child.project.config.extra_roots = list(self.project.config.extra_roots)
        child.project._resolver = None
        moved = child.project.root != self.project.root
        for sample_id in chosen:
            sample = copy.deepcopy(self.project.get_sample(sample_id))
            if moved:
                _rebase(sample, self.project.root, child.project.root)
            child.project.add_sample(sample)
        return child

    def catalog(self, counts: bool = False, sample_ids: Sequence[str] = ()):
        """The sample × technique matrix — what exists, and what does not.

        The gaps are the point. A campaign's measurement matrix is always
        sparse (beamtime is finite, a synthesis failed, someone was away that
        week) and a table of ticks is how you see which comparisons are
        actually available before building one.

        With *counts*, each cell is the number of files instead of a tick.
        """
        import pandas as pd

        modalities = self.project.modalities()
        chosen = ([self.project.get_sample(s) for s in sample_ids]
                  if sample_ids else self.samples())
        rows = []
        for sample in chosen:
            if sample is None:
                continue
            row: Dict[str, Any] = {"sample_id": sample.sample_id}
            for key in modalities:
                found = sample.get_measurements(modality=key)
                if counts:
                    row[key] = sum(len(m.resolve(self.resolver)) for m in found)
                else:
                    row[key] = bool(found)
            rows.append(row)

        frame = pd.DataFrame(rows)
        if "sample_id" in frame.columns:
            frame = frame.set_index("sample_id")
        return frame

    # ------------------------------------------------------------------
    # reading and drawing, by sample and technique
    # ------------------------------------------------------------------

    def frames(self, sample_id: str, modality: str = "", *, stage: str = "",
               role: str = ""):
        """The layer below a measurement: one row per file.

        A measurement is rarely one number — it is forty spectra taken while
        the reaction ran. Each row carries the frame's index and whatever its
        filename admitted about when (``t_s``) and how hot (``T_c``) it was
        taken, which is what makes ``plot(..., t=600)`` possible.
        """
        import pandas as pd

        from pyDataOrg.viz import show as _show

        measurement = self.measurement(sample_id, modality=modality,
                                       stage=stage, role=role)
        return pd.DataFrame(_show.frames(measurement, self.resolver))

    def data(self, sample_id: str, modality: str = "", *, stage: str = "",
             role: str = "", lazy: bool = False, **selection):
        """Read one measurement into arrays — no figure, just the numbers.

        What comes back follows the group, because that is what the data is:

        ===========  ====================================================
        curve        ``(x, Y, info)`` with ``Y`` of shape (n_frames, n_x)
        image        ``(array, info)``
        volume       ``(volume, info)``
        ===========  ====================================================

        Frame selectors (``frame=``, ``t=``, ``T=``, ``file=``) address the
        layer below; ``t`` and ``T`` take the nearest recorded value, since an
        acquisition clock never lands on a round number.

        With ``lazy=True`` nothing is read: you get a
        :class:`~pyDataOrg.analysis.lazy.LazyFrames` sequence that knows
        how many frames there are and opens one only when it is indexed. That
        is the difference between looking at the third of four hundred
        micrographs and reading twelve gigabytes to do it.

        >>> frames = org.data("S01", "tem", lazy=True)     # doctest: +SKIP
        >>> len(frames)                                    # nothing opened
        >>> array, info = frames[2]                        # one file opened
        >>> stack, info = frames.load()                    # all of them
        """
        from pyDataOrg.analysis import reading
        from pyDataOrg.viz import show as _show

        measurement = self.measurement(sample_id, modality=modality,
                                       stage=stage, role=role)
        group = measurement.group

        if lazy:
            from pyDataOrg.analysis import lazy as _lazy

            if selection:
                raise TypeError(
                    "lazy=True returns every frame, so frame=/t=/T=/file= do "
                    "not apply — index the result instead: "
                    "data(..., lazy=True)[2]")
            return _lazy.frames_for(measurement, self.resolver)

        if group in ("volume", "image"):
            unknown = set(selection) - {"frame", "t", "T", "file"}
            if unknown:
                raise TypeError(
                    f"{group} data takes only frame=, t=, T= and file=; "
                    f"got {', '.join(sorted(unknown))}")
        if group == "volume":
            return reading.load_volume(measurement, self.resolver)
        if group == "image":
            index = _show.select_frame(
                measurement, self.resolver,
                n_available=len(measurement.resolve(self.resolver)),
                **selection)
            return reading.load_image(measurement, self.resolver, index)
        return _show.curve_data(measurement, self.resolver, **selection)

    def plot(self, sample_id: str, modality: str = "", *, stage: str = "",
             role: str = "", engine: str = "static", **options):
        """Draw one measurement, chosen by sample and technique.

        The figure follows what the data *is*, not which instrument made it:
        a curve gets lines (coloured by time when the filenames carry a
        clock), an image gets a percentile-clipped heatmap on calibrated axes
        where the file knew its scale, a volume gets a slab projection — or,
        with ``engine="interactive"``, something you can turn around.

        >>> wb.plot("S05", "uvvis")                        # doctest: +SKIP
        >>> wb.plot("S05", "uvvis", t=600)      # nearest frame to 600 s
        >>> wb.plot("S05", "tem", frame=2)                 # doctest: +SKIP
        >>> wb.plot("S05", "tomo", engine="interactive", mode="volume")

        Returns a matplotlib ``Axes``, or a Plotly ``Figure`` when
        *engine* is ``"interactive"``.
        """
        from pyDataOrg.viz import show as _show

        measurement = self.measurement(sample_id, modality=modality,
                                       stage=stage, role=role)
        return _show.figure(measurement, self.resolver, engine=engine, **options)

    def overlay(self, modality: str, *, sample_ids: Sequence[str] = (),
                stage: str = "", role: str = "",
                reduce: str = "last", engine: str = "static",
                verbose: bool = True, **options):
        """One curve per sample — the across-samples comparison.

        Draws the basket by default; *sample_ids* overrides it, so a one-off
        comparison needs neither a filter nor a subset::

            org.overlay("waxs1d", sample_ids=["S01", "S04", "S06"])

        Many-frame measurements are collapsed by *reduce* first, because the
        comparison is between samples and forty frames of each would bury it.
        Samples whose files do not resolve are skipped and named, rather than
        taking the figure down.
        """
        from pyDataOrg.viz import show as _show

        wanted = tuple(sample_ids) if sample_ids else self.active
        measurements = self.project.measurements(modality=modality,
                                                 stage=stage,
                                                 sample_ids=wanted)
        if role:
            measurements = [m for m in measurements if m.role == role]

        skipped: List[str] = []
        figure = _show.overlay(measurements, self.resolver, reduce=reduce,
                               engine=engine, skipped=skipped, **options)
        if skipped and verbose:
            print(f"skipped {len(skipped)}: " + "; ".join(skipped[:3])
                  + (" …" if len(skipped) > 3 else ""))
        return figure

    # ------------------------------------------------------------------
    # results: analysis output, linked back like any other data
    # ------------------------------------------------------------------

    @property
    def results_dir(self) -> Path:
        """Where stored results go: ``results/`` beside the store."""
        from pyDataOrg.analysis import store as _store

        return Path(self.project.store_path).parent / _store.RESULTS_DIR

    def link_result(self, result, *, folder: Union[str, Path, None] = None,
                    write: bool = True) -> Measurement:
        """Persist an :class:`AnalysisResult` and link it onto its sample.

        The scalars already live in the store as ``derived.*``; what this adds
        is the **curves** — the fitted line, the residuals — written beside the
        organiser and referenced like any other data. A fit is a measurement
        of a measurement, so it needs no second mechanism: it comes back with
        ``result()``, draws with ``plot_result()``, and survives being
        reopened months later without the analysis being run again.

        *folder* is where the file goes (default :attr:`results_dir`; a
        relative one is relative to the organizer's folder). With
        *write* off, the values stay in the file only: nothing is added to
        the organizer's ``derived.*`` columns, and :meth:`results` reads
        them back.

        >>> fit = wb.run("peak_fit", "S05")             # doctest: +SKIP
        >>> wb.link_result(fit)                            # doctest: +SKIP
        """
        from pyDataOrg.analysis import get_analysis
        from pyDataOrg.analysis import store as _store

        sample = self.project.get_sample(result.sample_id)
        if sample is None:
            raise KeyError(f"unknown sample {result.sample_id!r}")

        target = Path(folder).expanduser() if folder else self.results_dir
        if not target.is_absolute():               # relative to the organizer
            target = Path(self.project.root) / target
        path = _store.save_result(result, target)
        # Recorded relative to the organizer's folder, as every path is —
        # ``results/…`` beside it, ``../Project/Results/…`` in a project
        # folder next to it — so the fits travel with the folders.
        try:
            recorded = Path(os.path.relpath(Path(path).absolute(),
                                            self.project.root)).as_posix()
        except ValueError:                 # another drive: nothing relative
            recorded = str(path)
        # A rerun writes where a missing result was looked for: the resolver
        # must not keep answering "missing".
        self.resolver.forget(recorded)

        source = sample.get_measurement(result.measurement_id)
        if write and result.ok:
            prefix = ""
            try:
                spec = get_analysis(result.analysis)
                prefix = spec.prefix_for(source) if source is not None else ""
            except KeyError:
                pass
            result.write_to(sample, prefix=prefix)

        # The role carries the modality it was fitted on, for the same reason
        # the derived columns do: peak-fitting a UV-Vis band and then a
        # diffraction peak are two results, and a shared id would make the
        # second quietly replace the first. A sample with two measurements of
        # one modality (roles "before" and "after") keeps one result of each,
        # so the source's role goes in too.
        source_modality = source.modality if source is not None else ""
        source_role = source.role if source is not None else ""
        role = (f"{result.analysis}-{source_modality}" if source_modality
                else result.analysis)
        if source_role:
            role = f"{role}-{source_role}"

        return self.project.link(
            result.sample_id, "fit", recorded, stage="analysis",
            role=role, alias=False, check=False,
            label=f"{result.analysis} of {result.measurement_id}",
            meta={"analysis": result.analysis,
                  "source_measurement": result.measurement_id,
                  "ran_on": result.diagnostics.get("ran_on",
                                                   result.measurement_id),
                  "source_modality": source_modality,
                  "source_role": source_role,
                  "ok": result.ok},
        )

    def _stored_fit(self, sample_id: str, analysis: str = "",
                    modality: str = "", role: str = "") -> Measurement:
        """The one stored fit matching, or an error naming the candidates."""
        sample = self.project.get_sample(sample_id)
        if sample is None:
            raise KeyError(f"unknown sample {sample_id!r}")

        found = sample.get_measurements(modality="fit")
        if analysis:
            found = [m for m in found
                     if m.meta.get("analysis") == analysis
                     or m.role in (analysis, f"{analysis}-{modality}")]
        if modality:
            found = [m for m in found
                     if m.meta.get("source_modality") == modality]
        if role:
            found = [m for m in found if m.meta.get("source_role") == role]

        if len(found) == 1:
            return found[0]

        catalogue = ", ".join(
            f"{m.meta.get('analysis', m.role)} of "
            f"{m.meta.get('source_modality', '?')}"
            + (f" ({m.meta['source_role']})" if m.meta.get("source_role") else "")
            for m in sample.get_measurements(modality="fit"))
        if not found:
            raise KeyError(
                f"{sample_id} has no stored {analysis or 'fit'} result"
                + (f"; it has: {catalogue}" if catalogue else
                   ". Run an analysis with link=True first."))
        raise KeyError(
            f"{sample_id} has {len(found)} stored results matching: "
            f"{catalogue}. Narrow with modality= or role=.")

    def result(self, sample_id: str, analysis: str = "", *,
               modality: str = "", role: str = ""):
        """Load a stored result back. Returns an :class:`AnalysisResult`.

        ``modality=`` picks between two fits of the same analysis on one
        sample — a peak fit of the spectrum and one of the diffraction
        pattern are two results, not one; ``role=`` between fits of two
        measurements of one modality (the role of the measurement fitted).
        """
        from pyDataOrg.analysis import store as _store

        measurement = self._stored_fit(sample_id, analysis, modality, role)
        paths = measurement.resolve(self.resolver)
        if not paths:
            raise FileNotFoundError(
                f"{measurement.measurement_id} does not resolve: the result "
                f"file was moved or never written here.")
        return _store.load_result(paths[0])

    def results(self, all_samples: bool = False, analysis: str = ""):
        """Every stored result as a table — what has been analysed, and how.

        One row per stored result, with its values read from the file;
        *analysis* keeps one analysis' results only.
        """
        import pandas as pd

        from pyDataOrg.analysis import store as _store

        rows = []
        samples = (self.project.sorted_samples() if all_samples
                   else [self.project.get_sample(s) for s in self.active])
        for sample in samples:
            if sample is None:
                continue
            for measurement in sample.get_measurements(modality="fit"):
                if analysis and measurement.meta.get(
                        "analysis", measurement.role) != analysis:
                    continue
                paths = measurement.resolve(self.resolver)
                row = {
                    "sample_id": sample.sample_id,
                    "analysis": measurement.meta.get("analysis",
                                                     measurement.role),
                    "modality": measurement.meta.get("source_modality", ""),
                    "role": measurement.meta.get("source_role", ""),
                    "of": measurement.meta.get("source_measurement", ""),
                    "ok": measurement.meta.get("ok", True),
                    "file": paths[0].name if paths else "",
                    "readable": bool(paths),
                }
                if paths:
                    meta = _store.peek(paths[0])
                    row.update({k: v for k, v in meta.get("values", {}).items()
                                if isinstance(v, (int, float, str, bool))})
                rows.append(row)
        return pd.DataFrame(rows)

    def plot_result(self, sample_id: str, analysis: str = "", *,
                    modality: str = "", role: str = "", engine: str = "static",
                    **options):
        """Redraw a stored fit over its data — no analysis is run."""
        from pyDataOrg.viz import show as _show

        return _show.result_figure(
            self.result(sample_id, analysis, modality=modality, role=role),
            engine=engine, **options)

    # ------------------------------------------------------------------
    # analysis
    # ------------------------------------------------------------------

    def analyses(self, sample_id: str = "", **kwargs) -> List[str]:
        """Analyses that apply — to one measurement, or to anything selected."""
        if sample_id:
            return [a.key for a in
                    _analysis.analyses_for(self.measurement(sample_id, **kwargs))]
        keys: List[str] = []
        for measurement in self.measurements():
            for item in _analysis.analyses_for(measurement):
                if item.key not in keys:
                    keys.append(item.key)
        return keys

    def _target(self, key: str, sample_id: str, **kwargs) -> Measurement:
        """Resolve the measurement an analysis should run on.

        The analysis' own ``applies_to`` does the narrowing, rather than
        copying its first declared modality: ``particle_sizing`` accepts TEM,
        SEM and optical, and a sample that has exactly one of them is not
        ambiguous even though the analysis names three.
        """
        spec = _analysis.get_analysis(key)
        sample = self.project.get_sample(sample_id)
        if sample is None:
            raise KeyError(f"unknown sample {sample_id!r}")

        found = [m for m in sample.get_measurements(**kwargs)
                 if spec.applies_to(m)]
        if len(found) == 1:
            return found[0]

        if not found:
            available = ", ".join(m.measurement_id for m in sample.measurements)
            raise KeyError(
                f"{sample_id} has nothing {key!r} can run on"
                + (f"; it has: {available}" if available else "")
            )
        raise KeyError(
            f"{sample_id} has {len(found)} measurements {key!r} could use: "
            f"{', '.join(m.measurement_id for m in found)}. "
            f"Narrow with modality=, stage= or role=."
        )

    def run_method(self, key: str, *inputs,
                   settings: Optional[Dict[str, Any]] = None, **options):
        """An analysis on arrays you are holding — the level below :meth:`run`.

        *inputs* are what the analysis takes as data (for a series of
        spectra: wavelength, frames, clock, and any per-sample fact such as
        a trigger time); *settings* are the same dict :meth:`run` and
        :meth:`batch` take. Settle the settings here, on arrays you can look
        at, then pass the same dict on. Nothing is loaded or stored.
        """
        return _analysis.run_method(key, *inputs, settings=settings, **options)

    def run(self, key: str, sample_id: str, *, modality: str = "",
            stage: str = "", role: str = "",
            settings: Optional[Dict[str, Any]] = None,
            overwrite: bool = False, link: bool = False,
            folder: Union[str, Path, None] = None, write: bool = False,
            verbose: bool = True, **options):
        """Run one analysis on one sample — or load it, if it was done.

        The measurement is found from the analysis' own declaration, so
        ``wb.run("uvvis_kinetics", "Sample000001")`` needs no further hints.
        *settings* (a dict) and keyword *options* are the analysis' settings.

        **Done before?** A result kept (linked) for this measurement with the
        same settings is loaded instead of run again — and, for an analysis
        that runs on another one's stored result, only if that input has not
        changed since. ``overwrite=True`` runs it regardless; a missing file
        or a result with no recorded settings is run again too.

        With *link* the result is kept: saved in *folder* (default
        :attr:`results_dir`) and linked onto the sample. *write* also puts
        its values in the organiser's ``derived.*`` columns; it is off here
        on purpose, as a single exploratory run should not silently change
        the results table.
        """
        where = {k: v for k, v in
                 (("modality", modality), ("stage", stage), ("role", role))
                 if v}
        measurement = self._target(key, sample_id, **where)
        options = {**(settings or {}), **options}
        result, status = self._run_one(key, measurement, options,
                                       overwrite=overwrite, link=link,
                                       folder=folder, write=write)
        if verbose and (status == "loaded" or (link and result.ok)):
            print(f"{key} {sample_id}: "
                  + ("done before with these settings; loaded"
                     if status == "loaded" else "ran; kept"))
        return result

    def _kept(self, key: str, measurement, settings: Dict[str, Any]):
        """The stored result of *key* on *measurement*, if it still stands."""
        from pyDataOrg.analysis import store as _store

        sample = self.project.get_sample(measurement.sample_id)
        spec = _analysis.get_analysis(key)
        for stored in sample.get_measurements(modality="fit"):
            meta = stored.meta or {}
            if meta.get("analysis") != key or meta.get(
                    "ran_on", meta.get("source_measurement")) \
                    != measurement.measurement_id:
                continue
            # The resolver caches what it found; the file may have gone since.
            paths = [path for path in stored.resolve(self.resolver)
                     if Path(path).exists()]
            if not paths:
                return None                       # the file is gone
            kept = _store.peek(paths[0])
            # Compared with the defaults filled in on both sides: a result
            # kept before a setting was added ran as its default does.
            if kept.get("settings") is None or not kept.get("ok", True) \
                    or spec.settings_for(kept["settings"]) != settings:
                return None                       # other settings, or failed
            if spec.results_of:
                inputs = measurement.resolve(self.resolver)
                now = _store.peek(inputs[0]).get("settings", {}) if inputs else None
                if kept.get("diagnostics", {}).get("of_settings") != now:
                    return None                   # its input was redone
            return _store.load_result(paths[0])
        return None

    def kept_settings(self, key: str, sample_id: str = "", *,
                      modality: str = "") -> Dict[str, Any]:
        """The settings *key*'s kept results were made with — the most
        common, if they differ; ``{}`` when nothing is kept. With
        *sample_id*, the settings of that sample's kept result; with
        *modality*, of its results on that technique only.

        Pass them on and new samples are analysed the way the others were,
        while the kept ones load::

            wb.batch(key, settings=wb.kept_settings(key), link=True)

        Across samples, only settings this version of the analysis can run
        count (a co-worker's results, merged in, may have been made by
        another), and without those picked by hand for one sample
        (:attr:`Analysis.per_sample`); a sample's own are returned as kept.
        """
        import json
        from collections import Counter

        from pyDataOrg.analysis import store as _store

        spec = _analysis.ANALYSIS_REGISTRY.get(key)
        known = set(spec.settings_for()) if spec is not None else None

        if sample_id:
            sample = self.project.get_sample(sample_id)
            found = sample.get_measurements(modality="fit") if sample else []
        else:
            found = self.project.measurements(modality="fit")
        counts: Counter = Counter()
        for stored in found:
            meta = stored.meta or {}
            if meta.get("analysis") != key or (
                    modality and meta.get("source_modality") != modality):
                continue
            paths = [path for path in stored.resolve(self.resolver)
                     if Path(path).exists()]
            settings = _store.peek(paths[0]).get("settings") if paths else None
            if settings and not sample_id and spec is not None:
                settings = {k: v for k, v in settings.items()
                            if k not in spec.per_sample}
            if settings and (sample_id or known is None or set(settings) <= known):
                counts[json.dumps(settings, sort_keys=True)] += 1
        return json.loads(counts.most_common(1)[0][0]) if counts else {}

    # ------------------------------------------------------------------
    # kept results across the project: what is done, what is new
    #
    # A *target* is an analysis key, or ``key@modality`` for an analysis
    # that runs on more than one technique: peak fitting the diffraction
    # patterns and peak fitting the spectra are two things to keep up to
    # date, with two sets of settings.
    # ------------------------------------------------------------------

    @staticmethod
    def _split(target: str):
        key, _, modality = str(target).partition("@")
        return key, modality

    def runnable(self, target: str) -> List[str]:
        """Samples with the data *target* runs on. For an analysis of another
        one's results (``results_of``), the samples that one runs on."""
        key, modality = self._split(target)
        upstream = _analysis.get_analysis(key).results_of
        if upstream:
            return self.runnable(upstream[0] + (f"@{modality}" if modality
                                                else ""))
        return list(dict.fromkeys(
            m.sample_id for m in _analysis.targets(self.project, key,
                                                   modality=modality)))

    def kept_ids(self, target: str) -> List[str]:
        """Samples with a readable kept result of *target*."""
        key, modality = self._split(target)
        table = self.results(all_samples=True, analysis=key)
        if table.empty:
            return []
        rows = table["readable"].astype(bool)
        if modality:
            rows &= table["modality"].eq(modality)
        return list(dict.fromkeys(table.loc[rows, "sample_id"]))

    def new_samples(self, target: str) -> List[str]:
        """Samples *target* could run on that have no kept result of it yet."""
        kept = set(self.kept_ids(target))
        return [s for s in self.runnable(target) if s not in kept]

    def status(self, targets: Sequence[str]):
        """One row per target: samples with data, kept, new."""
        import pandas as pd

        rows = []
        for target in targets:
            can, kept = self.runnable(target), set(self.kept_ids(target))
            rows.append({"analysis": target, "samples with data": len(can),
                         "kept": len(kept & set(can)),
                         "new": sum(s not in kept for s in can)})
        return pd.DataFrame(rows)

    def kept_analyses(self) -> List[str]:
        """The targets with at least one kept result — ``key``, or
        ``key@modality`` for an analysis that runs on several techniques —
        each after any whose results it runs on: the order
        :meth:`analyse_new` wants."""
        table = self.results(all_samples=True)
        found: List[str] = []
        for _, row in table.iterrows():
            key = row["analysis"]
            if key not in _analysis.ANALYSIS_REGISTRY:
                continue
            spec = _analysis.get_analysis(key)
            several = not spec.results_of and len(spec.modalities) != 1
            target = f"{key}@{row['modality']}" if several and \
                row.get("modality") else key
            if target not in found:
                found.append(target)
        ordered: List[str] = []

        def visit(target: str) -> None:
            if target in ordered:
                return
            for upstream in _analysis.get_analysis(
                    self._split(target)[0]).results_of:
                for other in found:
                    if self._split(other)[0] == upstream:
                        visit(other)
            ordered.append(target)

        for target in found:
            visit(target)
        return ordered

    def analyse_new(self, targets: Sequence[str], *, overwrite: bool = False,
                    progress=None, link: bool = True, write: bool = False,
                    folder: Union[str, Path, None] = None):
        """Run *targets*, in order, on the samples that have no kept result
        yet — every sample, with *overwrite* — with the settings the kept
        ones were made with (:meth:`kept_settings`), and keep the results.

        This is what keeps a growing campaign up to date: new records come
        in, and one call analyses exactly the new samples the way the others
        were. List an analysis of another's results after that one
        (:meth:`kept_analyses` does). Nothing is saved: call :meth:`save`.
        Returns ``{target: batch table}``; *progress* is called as
        ``progress(index, target, n_samples)``.

        A sample kept with settings picked by hand for it
        (:attr:`Analysis.per_sample`) runs again with its own.
        """
        import json

        import pandas as pd

        done = {}
        for index, target in enumerate(targets):
            key, modality = self._split(target)
            ids = self.runnable(target) if overwrite \
                else self.new_samples(target)
            if progress is not None:
                progress(index, target, len(ids))
            if not ids:                        # an empty list would mean all
                continue
            shared = self.kept_settings(key, modality=modality)
            own = _analysis.get_analysis(key).per_sample if overwrite else ()
            groups: Dict[str, Tuple[Dict[str, Any], List[str]]] = {}
            for sample_id in ids:
                settings = shared
                if own:
                    kept = self.kept_settings(key, sample_id, modality=modality)
                    if any(kept.get(name) for name in own):
                        settings = kept
                groups.setdefault(json.dumps(settings, sort_keys=True,
                                             default=str),
                                  (settings, []))[1].append(sample_id)
            tables = [self.batch(key, members, settings=settings,
                                 modality=modality, overwrite=overwrite,
                                 verbose=False, link=link, write=write,
                                 folder=folder)
                      for settings, members in groups.values()]
            done[target] = (tables[0] if len(tables) == 1
                            else pd.concat(tables, ignore_index=True))
        return done

    def keep_results(self, target: str,
                     sample_ids: Union[str, Sequence[str], None] = None, *,
                     settings: Optional[Dict[str, Any]] = None,
                     upstream: Optional[Dict[str, Any]] = None,
                     progress=None, link: bool = True, write: bool = False,
                     folder: Union[str, Path, None] = None):
        """Keep *target* with *settings* on *sample_ids* (default: every
        sample it runs on) — kept results with the same settings load, the
        rest run.

        For an analysis of another's results, that one is kept first, with
        *upstream* settings (default: its kept ones). Returns
        ``{key: batch table}`` for each analysis run.
        """
        key, modality = self._split(target)
        if isinstance(sample_ids, str):
            sample_ids = [sample_ids]
        can = self.runnable(target)
        ids = can if sample_ids is None else [s for s in sample_ids if s in can]
        done = {}
        if not ids:
            return done
        keep = dict(verbose=False, progress=progress, link=link, write=write,
                    folder=folder)
        before = _analysis.get_analysis(key).results_of
        if before:
            done[before[0]] = self.batch(
                before[0], ids, modality=modality,
                settings=(self.kept_settings(before[0], modality=modality)
                          if upstream is None else upstream), **keep)
            modality = ""            # the analysis runs on the stored results
        done[key] = self.batch(key, ids, settings=settings or {},
                               modality=modality, **keep)
        return done

    def _run_one(self, key: str, measurement, options: Dict[str, Any], *,
                 overwrite: bool, link: bool, folder, write: bool,
                 prefix: Optional[str] = None):
        """Load or run one measurement; keep and write as asked.
        Returns ``(result, status)``, status ``loaded``, ``ran`` or ``failed``."""
        spec = _analysis.get_analysis(key)
        settings = spec.settings_for(options)
        sample = self.project.get_sample(measurement.sample_id)
        prefix = spec.prefix_for(measurement) if prefix is None else prefix

        # A result kept with these very settings loads — even one made by
        # another version of the analysis, with settings this one has not
        # got (a co-worker's, merged in); only a run refuses unknown names.
        result = None if overwrite else self._kept(key, measurement, settings)
        if result is not None:
            if write:
                result.write_to(sample, prefix=prefix)
            return result, "loaded"

        spec.settings_for(options, strict=spec.kernel is not None)
        result = _analysis.run(key, measurement, self.resolver, **options)
        if result.ok and write:
            result.write_to(sample, prefix=prefix)
        if result.ok and link:
            self.link_result(result, folder=folder, write=False)
        return result, ("ran" if result.ok else "failed")

    def fit(self, sample_id: str, modality: str = "", *,
            analysis: str = "peak_fit", stage: str = "", role: str = "",
            **params):
        """Try one fit on one sample and hand back the result — nothing stored.

        The deliberate first step of an analysis: settle the parameters on a
        sample you can look at, *then* spend them on the whole set. Running
        the batch first and reading its R² column afterwards is the same work
        in the order that hides the mistake.

        >>> params = dict(x_range=(2.3, 3.0), n_peaks=1, background="linear")
        >>> result = org.fit("S01", "waxs1d", **params)        # +SKIP
        >>> org.plot_fit(result)                                # +SKIP
        >>> org.batch("peak_fit", modality="waxs1d", link=True, **params)

        Returns the :class:`AnalysisResult` and draws nothing: looking at it
        is :meth:`plot_fit`, a second call, because a function that fits and
        draws can be used for neither on its own.

        This is still a convenience: it finds the measurement for you. When
        the fit itself is what needs attention, skip it and call the kernel on
        the arrays, which takes no project and no files::

            from pyDataOrg.analysis import fit_peaks
            from pyDataOrg.viz.plots import plot_fit

            x, Y, info = org.data("S01", "waxs1d")
            fit = fit_peaks(x, Y[0], n_peaks=2, x_range=(2.5, 3.6))
            plot_fit(fit.x, fit.y, fit.y_fit, fit.residual)

        See ``docs/kernel_adapter_rule.md``.
        """
        if "show" in params:
            raise TypeError(
                "fit() no longer draws — analysing and plotting are separate "
                "calls. Use: result = org.fit(...); org.plot_fit(result)")
        where = {k: v for k, v in (("modality", modality), ("stage", stage),
                                   ("role", role)) if v}
        measurement = self._target(analysis, sample_id, **where)
        return _analysis.run(analysis, measurement, self.resolver, **params)

    def plot_fit(self, result, *, ax=None, engine: str = "static",
                 **options):
        """Draw a result you are holding — no store, no file, no round trip.

        Fits run nothing here: *result* is what :meth:`fit`, :meth:`run` or
        :meth:`result` returned. A result with a fitted curve is drawn over
        its data with the residuals beneath — split off the bottom of *ax*
        when one is given. Returns what it drew on.
        """
        from pyDataOrg.viz import show as _show

        return _show.result_figure(result, engine=engine, ax=ax, **options)

    def batch(self, key: str, sample_ids: Union[str, Sequence[str], None] = None,
              *, settings: Optional[Dict[str, Any]] = None,
              overwrite: bool = False, write: bool = True, link: bool = False,
              folder: Union[str, Path, None] = None, verbose: bool = True,
              modality: str = "", stage: str = "", role: str = "",
              prefix: Optional[str] = None, progress=None, **options):
        """Run an analysis over many samples — :meth:`run`, sample by sample.

        *sample_ids* is one id, a list, or ``None`` for the basket (every
        sample when nothing is selected). *settings* (a dict) and keyword
        *options* are the analysis' settings, the same for every sample.

        A sample whose result was kept with the same settings is loaded, not
        run again (``overwrite=True`` runs everything). With *link* each new
        result is saved — in *folder*, or :attr:`results_dir` beside the
        organiser — and linked onto its sample; *write* puts the values in
        the ``derived.*`` columns. ``write=False, link=True`` keeps the values
        in the files only.

        Returns one row per measurement, with ``status`` = ``ran``,
        ``loaded`` or ``failed`` and, for a failure, the ``message``.
        """
        import pandas as pd

        from pyDataOrg.analysis.result import AnalysisResult

        if sample_ids is None:
            ids = self.active
        elif isinstance(sample_ids, str):
            ids = [sample_ids]
        else:
            ids = list(sample_ids)
        options = {**(settings or {}), **options}
        spec = _analysis.get_analysis(key)
        spec.settings_for(options, strict=spec.kernel is not None)

        found = _analysis.targets(self.project, key, sample_ids=ids,
                                  modality=modality, stage=stage, role=role)
        rows = []
        for index, measurement in enumerate(found):
            if progress is not None:
                progress(index, len(found), measurement)
            try:
                result, status = self._run_one(
                    key, measurement, options, overwrite=overwrite, link=link,
                    folder=folder, write=write, prefix=prefix)
            except Exception as exc:  # one bad run must not end the batch
                result = AnalysisResult.failure(
                    key, f"{type(exc).__name__}: {exc}",
                    sample_id=measurement.sample_id,
                    measurement_id=measurement.measurement_id)
                status = "failed"
            rows.append({**result.to_row(), "status": status})

        frame = pd.DataFrame(rows)
        if verbose:
            print(f"{key}: {_analysis.batch_report(frame)}")
        return frame

    def run_all(self, keys: Sequence[str] = (), *, write: bool = True,
                verbose: bool = True, **options) -> Dict[str, Any]:
        """Run several analyses over the basket; returns ``{key: table}``."""
        keys = keys or self.analyses()
        return {key: self.batch(key, write=write, verbose=verbose, **options)
                for key in keys}

    # ------------------------------------------------------------------
    # segmentation: the analysis, then its picture
    # ------------------------------------------------------------------

    def segment(self, sample_id: str, modality: str = "tem", *,
                image_index: int = 0, stage: str = "", role: str = "",
                **options):
        """Segment one micrograph — the check before trusting a size table.

        Returns a :class:`~pyDataOrg.analysis.imaging.Segmentation` and
        draws nothing; :meth:`plot_segmentation` draws it::

            seg = org.segment("S03", "tem", image_index=1)
            org.plot_segmentation(seg)
        """
        from pyDataOrg.analysis.imaging import segment_micrograph

        measurement = self.measurement(sample_id, modality=modality,
                                       stage=stage, role=role)
        return segment_micrograph(measurement, self.resolver,
                                  image_index=image_index, **options)

    # ------------------------------------------------------------------
    # plots of finished results — each one draws, none of them analyses
    # ------------------------------------------------------------------

    @staticmethod
    def _finished(result, method: str, analysis: str):
        """Refuse a sample id where a result is expected, and say why."""
        if isinstance(result, str):
            raise TypeError(
                f"{method}() draws a finished result and runs nothing. "
                f"Analyse first, then plot: "
                f"result = wb.run({analysis!r}, {result!r}); "
                f"wb.{method}(result)")
        return result

    def plot_segmentation(self, segmentation, ax=None, **options):
        """Particle outlines over the raw micrograph — always check this.

        *segmentation* is what :meth:`segment` returned.
        """
        from pyDataOrg.viz import plots

        if isinstance(segmentation, str):
            raise TypeError(
                "plot_segmentation() draws a segmentation and runs nothing. "
                f"seg = wb.segment({segmentation!r}); "
                "wb.plot_segmentation(seg)")
        return plots.plot_segmentation(segmentation, ax=ax, **options)

    def plot_kinetics(self, result, ax=None, **options):
        """A kinetics result: band traces and the fitted log-ratio."""
        from pyDataOrg.viz import plots

        result = self._finished(result, "plot_kinetics", "uvvis_kinetics")
        return plots.plot_kinetics(result, ax=ax, **options)

    def plot_spectra(self, result, ax=None, **options):
        """The spectra a result carries, coloured by time."""
        from pyDataOrg.viz import plots

        result = self._finished(result, "plot_spectra", "uvvis_spectra")
        return plots.plot_spectra(result, ax=ax, **options)

    def plot_endpoint(self, result, ax=None, **options):
        """A plasmon-band result: the endpoint spectrum, peak and width marked."""
        from pyDataOrg.viz import plots

        result = self._finished(result, "plot_endpoint", "uvvis_spectra")
        return plots.plot_endpoint_spectrum(result, ax=ax, **options)

    def plot_sizes(self, result, ax=None, **options):
        """A particle-sizing result as a pooled size histogram."""
        from pyDataOrg.viz import plots

        result = self._finished(result, "plot_sizes", "particle_sizing")
        return plots.plot_size_distribution(result, ax=ax, **options)

    def plot_compare(self, x: str, y: str, color_by: str = "", ax=None,
                     **options):
        """Scatter a derived quantity against a synthesis parameter."""
        from pyDataOrg.viz import plots

        return plots.plot_compare(self.table(all_samples=not self._basket),
                                  x, y, color_by=color_by, ax=ax, **options)

    def plot_overlay(self, modality: str = "uvvis", stage: str = "catalysis",
                     wavelength: Optional[float] = None, ax=None, **options):
        """Overlay one curve per selected sample — the batch comparison plot.

        With *wavelength* given, the curve is that band's A(t); otherwise it is
        each sample's endpoint spectrum.
        """
        import numpy as np

        from pyDataOrg.analysis import frames as _frames
        from pyDataOrg.viz import plots

        curves: List[Tuple[str, Any, Any]] = []
        for measurement in self.measurements(modality=modality, stage=stage):
            try:
                series = _frames.load_series(measurement, self.resolver,
                                             **options)
            except (FileNotFoundError, ValueError):
                continue
            if wavelength is None:
                curves.append((measurement.sample_id,
                               series.wavelength, series.absorbance[-1]))
            else:
                curves.append((measurement.sample_id,
                               np.asarray(series.t_s) / 60.0,
                               series.trace(wavelength)))

        if not curves:
            raise ValueError(
                f"no readable {modality}/{stage} measurements in the selection")

        if wavelength is None:
            return plots.plot_curves(curves, ax=ax, xlabel="wavelength (nm)",
                                     ylabel="absorbance",
                                     title="endpoint spectra")
        return plots.plot_curves(curves, ax=ax, xlabel="time (min)",
                                 ylabel=f"A({wavelength:.0f} nm)",
                                 title=f"A({wavelength:.0f} nm) over time")


def _rebase(sample: Sample, old_root: Path, new_root: Path) -> None:
    """Keep *sample*'s relative paths pointing at the same files from *new_root*.

    A relative path means "relative to the organizer's folder", so a copy
    saved in another folder has to say the same thing from there.
    """
    import os

    def move(path: str) -> str:
        if not path or not is_relative(path):
            return path
        return Path(os.path.relpath(Path(old_root) / path, new_root)).as_posix()

    for measurement in sample.measurements:
        measurement.paths = [move(p) for p in measurement.paths]
        measurement.pattern = move(measurement.pattern)
        measurement.aux = {k: move(v) if isinstance(v, str) else v
                           for k, v in measurement.aux.items()}


class Organizer(Workbench):
    """One named file that knows where a campaign's data is.

    ``Project``/``open_project`` assume a project *directory*: metadata in
    ``MetaData/``, data underneath, a store in a hidden ``.pydataorg/``.
    That is right when the directory is the project.  It is the wrong shape
    when the data is scattered across mounts that are not going to move and
    what you actually want is a single document naming all of it::

        org = Organizer("~/Repos/OrgDemo/demo.json")      # empty if new

        org.ingest(synthesis=Synthesis_dict)        # a live dict, not a path
        org.link("S05", "tem", "/mnt/scope/session17/")
        org.save()

    Reopening is the same call, and everything is back — links, parameters,
    derived values, and the results linked by :meth:`link_result`:

        org = Organizer("~/Repos/OrgDemo/demo.json")
        org.filter("`synthesis.temperature_C` > 90")
        org.plot("S05", "uvvis")
        org.plot_result("S05", "peak_fit")

    Parameters
    ----------
    store : path
        The JSON document.  A directory is accepted and gets
        ``organizer.json`` inside it.  Its parent is the project root, which
        is only used to resolve relative paths — the data can be anywhere.
    name : str, optional
        Display name.  Defaults to the file's stem.
    aliases : dict, optional
        ``{recorded_prefix: local_path_or_list}``, applied before anything
        else so an availability report means something straight away.
    server : str or Server, optional
        Which machine this is (see :mod:`pyDataOrg.servers`): its prefixes
        become aliases, under any given in *aliases*, and :meth:`local`
        rewrites a recorded path to this machine. ``None`` keeps the
        recorded paths; ``"auto"`` picks the server mounted here.
    """

    def __init__(self, store: Union[str, Path], name: str = "", *,
                 aliases: Optional[Dict[str, Union[str, Sequence[str]]]] = None,
                 server=None, basket: Sequence[str] = ()):
        from pyDataOrg import servers as _servers

        path = Path(store).expanduser()
        if path.is_dir() or not path.suffix:
            path = path / "organizer.json"
        path.parent.mkdir(parents=True, exist_ok=True)

        self.server = _servers.server(server)
        table: Dict[str, Union[str, Sequence[str]]] = dict(self.server.aliases())
        table.update(aliases or {})

        project = Project(path.parent, name=name, store_file=path)
        for prefix, candidates in table.items():
            project.add_alias(prefix, candidates)

        super().__init__(project, basket=basket)

    def local(self, path) -> str:
        """A path (or glob) as recorded → the same path on this machine."""
        return self.server.local(path)

    @property
    def path(self) -> Path:
        """The document this organizer reads and writes."""
        return Path(self.project.store_path)

    def ingest(self, source=None, **kwargs) -> List[str]:
        """Read metadata in — a live dict, or an authored file.

        >>> org.ingest(synthesis=Synthesis_dict)              # doctest: +SKIP
        >>> org.ingest(Synthesis_dict, stage="synthesis")     # doctest: +SKIP
        >>> org.ingest("MetaData/Synthesis_dict.py")          # doctest: +SKIP

        Pass ``replace=True`` to treat the dict as the whole truth for its
        stage, so that editing a record and re-ingesting removes what was
        popped instead of leaving it behind.
        """
        return self.project.ingest(source, **kwargs)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        chosen = f"{len(self._basket)} selected" if self._basket else "all"
        where = (f" on {self.server.name}"
                 if getattr(self, "server", None) is not None
                 and self.server.prefixes else "")
        return (f"<Organizer {self.project.config.name!r}{where}: "
                f"{len(self.project)} samples, {chosen} — "
                f"{display_path(self.path)}>")


__all__ = ["Workbench", "Organizer", "open_project", "new_organizer"]
