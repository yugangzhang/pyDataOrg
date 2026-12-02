"""Small-angle scattering in time: numbers to follow frame by frame.

Kernels on arrays — *q* (1/Å or 1/nm, as given) and *Y*, one I(q) per row
(a frame each) — for a series measured while particles form:

* :func:`invariant` — ``Q = ∫ q² I dq`` over a q window: proportional to
  the volume fraction of scatterers times their contrast (whatever their
  size), so it rises as material comes out of solution;
* :func:`guinier` / :func:`guinier_series` — ``I = I0 exp(−q² Rg² / 3)`` on
  the points with ``q·Rg`` below *qrg_max*: the radius of gyration (a
  sphere's ``Rg = √(3/5) R``) and the forward intensity ``I0`` (∝ N V²);
* :func:`window_mean` — mean I in a q window (a low-q one follows
  aggregation).

The size from a form-factor fit is :func:`pyDataOrg.analysis.fit_spheres`.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _rows(Y) -> np.ndarray:
    Y = np.asarray(Y, dtype=float)
    return Y[None, :] if Y.ndim == 1 else Y


def _window(q, q_min: Optional[float], q_max: Optional[float]) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    keep = np.isfinite(q)
    if q_min is not None:
        keep &= q >= q_min
    if q_max is not None:
        keep &= q <= q_max
    return keep


def invariant(q, Y, q_min: Optional[float] = None,
              q_max: Optional[float] = None) -> np.ndarray:
    """``∫ q² I dq`` of each row over *q_min*–*q_max* (trapezoids over the
    finite points; NaN with fewer than two)."""
    q = np.asarray(q, dtype=float)
    keep = _window(q, q_min, q_max)
    out = []
    for y in _rows(Y):
        ok = keep & np.isfinite(y)
        if ok.sum() < 2:
            out.append(np.nan)
            continue
        x = q[ok]
        order = np.argsort(x)
        out.append(float(np.trapezoid((x ** 2 * y[ok])[order], x[order])
                         if hasattr(np, "trapezoid")
                         else np.trapz((x ** 2 * y[ok])[order], x[order])))
    return np.asarray(out)


def window_mean(q, Y, q_min: float, q_max: float) -> np.ndarray:
    """The mean I of each row in *q_min*–*q_max* (NaN where none is finite)."""
    keep = _window(q, q_min, q_max)
    with np.errstate(invalid="ignore"):
        return np.asarray([np.nanmean(y[keep]) if np.isfinite(y[keep]).any() else np.nan
                           for y in _rows(Y)])


def guinier(q, y, *, qrg_max: float = 1.3, q_min: Optional[float] = None,
            q_max: Optional[float] = None, min_points: int = 5,
            iterations: int = 20) -> Tuple[float, float, int]:
    """``(Rg, I0, n_points)`` from the Guinier law on one curve.

    Starts from the points in *q_min*–*q_max* (all the low-q half when
    *q_max* is None), fits ``ln I`` against ``q²``, keeps the points with
    ``q·Rg ≤ qrg_max`` and fits again until the set settles. NaN when fewer
    than *min_points* points are left or I does not fall with q."""
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = _window(q, q_min, q_max) & np.isfinite(y) & (y > 0)
    if q_max is None and ok.any():
        ok &= q <= np.quantile(q[ok], 0.5)
    rg = np.nan
    used = ok.copy()
    for _ in range(max(1, int(iterations))):
        if used.sum() < min_points:
            return np.nan, np.nan, int(used.sum())
        slope, intercept = np.polyfit(q[used] ** 2, np.log(y[used]), 1)
        if slope >= 0:
            return np.nan, np.nan, int(used.sum())
        rg = float(np.sqrt(-3.0 * slope))
        nxt = ok & (q * rg <= qrg_max)
        if np.array_equal(nxt, used):
            return rg, float(np.exp(intercept)), int(used.sum())
        used = nxt
    if used.sum() < min_points:
        return np.nan, np.nan, int(used.sum())
    slope, intercept = np.polyfit(q[used] ** 2, np.log(y[used]), 1)
    if slope >= 0:
        return np.nan, np.nan, int(used.sum())
    return float(np.sqrt(-3.0 * slope)), float(np.exp(intercept)), int(used.sum())


def guinier_series(q, Y, **settings) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`guinier` on every row: ``(Rg, I0)`` arrays."""
    fits = [guinier(q, y, **settings) for y in _rows(Y)]
    return (np.asarray([f[0] for f in fits]), np.asarray([f[1] for f in fits]))


__all__ = ["invariant", "window_mean", "guinier", "guinier_series"]
