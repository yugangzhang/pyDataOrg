#!/usr/bin/env python3
"""
Curve shapes: many curves on one grid, how far apart they are, and which
belong together. **Kernels only** — arrays in, numbers out.

The question is often not "what is this curve's number" but "which runs
went the same way": growth traces that rose early or late, in one step or
two; decays, titrations, heating ramps. Put every curve on one grid
(:func:`on_grid`, scaled so only the shape counts), measure how far apart
each pair is (:func:`curve_distances`), cut them into groups
(:func:`group_curves`), and pick from them — the most typical member of each
group (:func:`typical`) or the members most unlike each other
(:func:`spread_out`).

>>> grid = np.linspace(0, 600, 61)
>>> Y = np.vstack([on_grid(t, y, grid, scale=(lo, hi)) for t, y, lo, hi in runs])  # doctest: +SKIP
>>> D = curve_distances(Y)                                     # doctest: +SKIP
>>> labels = group_curves(D, 3)                                # doctest: +SKIP
>>> typical(D, labels)                                         # doctest: +SKIP
{0: 4, 1: 0, 2: 7}
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def on_grid(x, y, grid, *, scale: Optional[Tuple[float, float]] = None,
            clip: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """*y(x)* interpolated onto *grid*; NaN outside the measured *x*.

    *scale* ``(lo, hi)`` maps ``lo`` to 0 and ``hi`` to 1 first (a baseline
    and a plateau), so curves of different heights compare by shape; *clip*
    then bounds the result (a spike cannot dominate a distance). Non-finite
    points are dropped before interpolating.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    grid = np.asarray(grid, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    out = np.full(grid.shape, np.nan)
    if x.size < 2:
        return out
    order = np.argsort(x)
    x, y = x[order], y[order]
    if scale is not None:
        lo, hi = (float(v) for v in scale)
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi == lo:
            return out
        y = (y - lo) / (hi - lo)
    inside = (grid >= x[0]) & (grid <= x[-1])
    out[inside] = np.interp(grid[inside], x, y)
    if clip is not None:
        out = np.clip(out, *clip)
    return out


def curve_distances(curves, *, min_shared: int = 3) -> np.ndarray:
    """Root-mean-square difference between every pair of curves.

    *curves* is ``(n_curves, n_points)`` on one grid. Each pair is compared
    over the points both have (finite in both); a pair sharing fewer than
    *min_shared* points gets NaN. The diagonal is 0.
    """
    Y = np.atleast_2d(np.asarray(curves, dtype=float))
    n = Y.shape[0]
    D = np.zeros((n, n))
    finite = np.isfinite(Y)
    for i in range(n):
        for j in range(i + 1, n):
            both = finite[i] & finite[j]
            d = (float(np.sqrt(np.mean((Y[i, both] - Y[j, both]) ** 2)))
                 if both.sum() >= min_shared else np.nan)
            D[i, j] = D[j, i] = d
    return D


def combine_distances(*distances, weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """Several distance matrices as one — the shapes of two channels of the
    same runs (an absorbance and a peak position): ``sqrt(sum (w·D)²)``.
    A pair one channel cannot compare (NaN) is judged on the others; NaN
    only when none can."""
    stack = np.stack([np.asarray(D, dtype=float) for D in distances])
    w = np.ones(len(stack)) if weights is None else np.asarray(weights, dtype=float)
    squares = (w[:, None, None] * stack) ** 2
    finite = np.isfinite(squares)
    out = np.sqrt(np.where(finite, squares, 0.0).sum(axis=0))
    out[~finite.any(axis=0)] = np.nan
    return out


def _filled(distances) -> np.ndarray:
    """Distances with NaN (pairs that cannot be compared) set to twice the
    largest finite one: as far apart as anything here."""
    D = np.array(distances, dtype=float)
    finite = D[np.isfinite(D)]
    D[~np.isfinite(D)] = 2.0 * (finite.max() if finite.size and finite.max() > 0 else 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def group_curves(distances, k: int, *, method: str = "average",
                 order=None) -> np.ndarray:
    """Cut the curves into *k* groups by hierarchical clustering of
    *distances* (``"average"`` linkage by default; any of scipy's).

    Labels are ``0 … k-1``: the largest group first, ties by the group's
    first member — or, given *order* (a value per curve, such as a half
    time), the group with the smallest median first. With *k* at or above
    the number of curves each is its own group.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    D = _filled(distances)
    n = D.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int)
    k = max(1, int(k))
    if k >= n:
        raw = np.arange(n)
    elif k == 1:
        raw = np.zeros(n, dtype=int)
    else:
        tree = linkage(squareform(D, checks=False), method=method)
        raw = fcluster(tree, t=k, criterion="maxclust")
    if order is None:
        def key(g):
            return (-int(np.sum(raw == g)), int(np.argmax(raw == g)))
    else:
        values = np.asarray(order, dtype=float)

        def key(g):
            within = values[raw == g]
            median = np.nanmedian(within) if np.isfinite(within).any() else np.inf
            return (median, int(np.argmax(raw == g)))
    groups = sorted(set(raw.tolist()), key=key)
    relabel = {g: i for i, g in enumerate(groups)}
    return np.array([relabel[g] for g in raw.tolist()], dtype=int)


def typical(distances, labels) -> Dict[int, int]:
    """The medoid of each group — the member with the smallest summed
    distance to the rest of its group: ``{label: index}``."""
    D = _filled(distances)
    labels = np.asarray(labels)
    out: Dict[int, int] = {}
    for label in sorted(set(labels.tolist())):
        members = np.flatnonzero(labels == label)
        within = D[np.ix_(members, members)].sum(axis=1)
        out[int(label)] = int(members[int(np.argmin(within))])
    return out


def spread_out(distances, n: int, *, start: Optional[int] = None,
               taken: Sequence[int] = ()) -> List[int]:
    """*n* curves as unlike each other as possible (farthest-point picking):
    start from *start* (default: the curve farthest from all the others on
    average), then add, each time, the curve whose nearest picked one is
    farthest away.

    With *taken* (curves already chosen, e.g. measured before), the *n*
    returned are new ones that fill the gaps the taken ones leave: each the
    farthest from everything taken or picked so far."""
    D = _filled(distances)
    count = D.shape[0]
    taken = [int(i) for i in taken]
    if count == 0 or n <= 0:
        return []
    if taken:
        chosen, picked = list(taken), []
    else:
        first = int(np.argmax(D.mean(axis=1))) if start is None else int(start)
        chosen = picked = [first]
    while len(picked) < min(n, count - len(taken)):
        nearest = D[:, chosen].min(axis=1)
        nearest[chosen] = -1.0
        best = int(np.argmax(nearest))
        if taken:
            picked.append(best)
        chosen.append(best)
    return picked


def settle_time(t, y, *, tol: float = 0.05, tail: int = 5,
                relative: bool = True) -> float:
    """When *y(t)* had settled: the first *t* after which every value stays
    within *tol* of its final level (the median of the last *tail* values;
    *tol* a fraction of that level when *relative*, else in *y*'s units).
    NaN values are left out; NaN when fewer than *tail* remain."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(y) < max(1, int(tail)):
        return np.nan
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    final = float(np.median(y[-int(tail):]))
    band = abs(final) * tol if relative else tol
    outside = np.flatnonzero(np.abs(y - final) > band)
    if outside.size == 0:
        return float(t[0])
    if outside[-1] == len(y) - 1:
        return np.nan
    return float(t[outside[-1] + 1])


# ---------------------------------------------------------------------------
# A curve where none was measured: from its neighbours
# ---------------------------------------------------------------------------

def local_linear(X, y, x_new, *, scale, width: float = 1.0,
                 ridge: float = 1e-3) -> Tuple[float, Dict[str, float]]:
    """*y* at *x_new* from the points *X* (a row each) near it: a straight
    plane fitted with Gaussian weights ``exp(−½ |(X − x)/scale|² / width²)``
    (*scale*: how far counts as near, per column; wider where fewer than a
    plane's worth of points are that near), so between points it
    interpolates and past them it extends the local trend.

    Returns ``(value, info)``: ``info`` has ``support`` (the effective
    number of points used), ``nearest`` (the scaled distance to the
    nearest) and ``outside`` (1.0 when *x_new* lies outside the points'
    range in any column — an extrapolation). NaN *y* are left out; with
    fewer than two usable points, NaN."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float)
    x = np.asarray(x_new, dtype=float).ravel()
    scale = np.broadcast_to(np.asarray(scale, dtype=float), x.shape)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[ok], y[ok]
    if len(y) < 2:
        return np.nan, {"support": float(len(y)), "nearest": np.nan, "outside": np.nan}
    Z = (X - x) / scale
    d2 = np.sum(Z ** 2, axis=1)
    # wide enough to hold a plane's worth of points: as far as the
    # (columns + 1)-th nearest when that is farther than *width*
    enough = min(len(y) - 1, Z.shape[1])
    reach = max(float(width), float(np.sqrt(np.sort(d2)[enough])))
    w = np.exp(-0.5 * d2 / reach ** 2)
    support = float(w.sum() ** 2 / np.sum(w ** 2))
    A = np.column_stack([np.ones(len(y)), Z])
    W = np.sqrt(w)[:, None]
    penalty = ridge * np.eye(A.shape[1])
    penalty[0, 0] = 0.0
    if support < 1.5:                       # one point carries it: their mean
        value = float(np.sum(w * y) / np.sum(w))
    else:
        coef = np.linalg.solve((A * W).T @ (A * W) + penalty, (A * W).T @ (W[:, 0] * y))
        value = float(coef[0])
    outside = float(np.any((x < X.min(axis=0)) | (x > X.max(axis=0))))
    return value, {"support": support, "nearest": float(np.sqrt(d2.min())),
                   "outside": outside}


def warp_to(t, y, marks_from: Sequence[float], marks_to: Sequence[float], grid) -> np.ndarray:
    """*y(t)* moved in time so that its landmarks *marks_from* (rising times,
    e.g. when it reached 10, 50 and 90 % of its rise) fall at *marks_to*,
    on *grid*: piecewise-linear between landmarks, shifted beyond them
    (the time before the first is stretched from the grid's start)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    grid = np.asarray(grid, dtype=float)
    src = np.asarray(marks_from, dtype=float)
    dst = np.asarray(marks_to, dtype=float)
    if src.size != dst.size or not (np.all(np.diff(src) > 0) and np.all(np.diff(dst) > 0)):
        raise ValueError("landmarks must rise and pair up")
    start = min(grid[0], src[0], dst[0])
    knots_to = np.concatenate([[start], dst])
    knots_from = np.concatenate([[start], src])
    back = np.interp(grid, knots_to, knots_from)
    beyond = grid > dst[-1]
    back[beyond] = grid[beyond] - dst[-1] + src[-1]
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return np.full(grid.shape, np.nan)
    out = np.interp(back, t[ok], y[ok], left=np.nan, right=np.nan)
    return out


__all__ = ["settle_time", "local_linear", "warp_to", "on_grid", "curve_distances", "combine_distances", "group_curves",
           "typical", "spread_out"]
