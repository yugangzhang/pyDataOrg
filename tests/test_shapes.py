"""Curve shapes: grid, distances, groups, picks — on curves with a known answer."""

import numpy as np
import pytest

from pyDataOrg.analysis import (
    combine_distances, curve_distances, group_curves, on_grid, spread_out, typical,
)


def sigmoid(t, t50, width=20.0, lo=0.1, hi=1.3):
    return lo + (hi - lo) / (1.0 + np.exp(-(t - t50) / width))


T = np.arange(0.0, 900.0, 5.0)
GRID = np.arange(0.0, 900.0, 10.0)


def test_on_grid_scales_baseline_to_plateau_and_leaves_outside_empty():
    y = on_grid(T[20:], sigmoid(T[20:], 400), GRID, scale=(0.1, 1.3))
    assert np.isnan(y[GRID < T[20]]).all()
    inside = y[np.isfinite(y)]
    assert inside.min() > -0.01 and inside.max() < 1.01
    assert abs(y[GRID == 400][0] - 0.5) < 1e-6
    spiky = sigmoid(T, 400)
    spiky[4] = 9.0                              # at t = 20 s, a grid point
    assert np.nanmax(on_grid(T, spiky, GRID, scale=(0.1, 1.3), clip=(-0.5, 1.5))) == 1.5
    assert np.isnan(on_grid(T, spiky, GRID, scale=(1.0, 1.0))).all()


def test_distances_compare_only_where_both_curves_are():
    a = on_grid(T, sigmoid(T, 300), GRID, scale=(0.1, 1.3))
    b = on_grid(T[:90], sigmoid(T[:90], 300), GRID, scale=(0.1, 1.3))
    c = on_grid(T, sigmoid(T, 600), GRID, scale=(0.1, 1.3))
    D = curve_distances(np.vstack([a, b, c]))
    assert D[0, 1] < 1e-9                       # same curve, b just shorter
    assert D[0, 2] > 0.3 and np.allclose(D, D.T) and np.all(np.diag(D) == 0)
    lonely = np.full(GRID.size, np.nan)
    lonely[:2] = 0.5
    assert np.isnan(curve_distances(np.vstack([a, lonely]))[0, 1])


def test_two_families_fall_into_two_groups_with_the_middle_one_typical():
    early = [sigmoid(T, t50) for t50 in (240, 260, 280)]
    late = [sigmoid(T, t50, width=60) for t50 in (600, 620, 640, 660, 680)]
    Y = np.vstack([on_grid(T, y, GRID, scale=(0.1, 1.3)) for y in early + late])
    D = curve_distances(Y)
    labels = group_curves(D, 2)
    assert list(labels) == [1, 1, 1, 0, 0, 0, 0, 0]        # the larger group is 0
    assert typical(D, labels) == {0: 5, 1: 1}
    assert list(group_curves(D, 20)) == list(range(8))
    assert set(group_curves(D, 1)) == {0}


def test_spread_out_picks_the_extremes_first():
    Y = np.vstack([on_grid(T, sigmoid(T, t50), GRID, scale=(0.1, 1.3))
                   for t50 in (200, 300, 400, 500, 600, 700)])
    D = curve_distances(Y)
    picked = spread_out(D, 3)
    assert set(picked[:2]) == {0, 5}
    assert picked[2] in (2, 3)
    assert spread_out(D, 2, start=2)[0] == 2
    assert sorted(spread_out(D, 10)) == list(range(6))     # each once, no more


def test_groups_can_be_ordered_by_a_value_and_channels_combined():
    early = [sigmoid(T, t50) for t50 in (240, 260, 280)]
    late = [sigmoid(T, t50, width=60) for t50 in (600, 620, 640, 660, 680)]
    Y = np.vstack([on_grid(T, y, GRID, scale=(0.1, 1.3)) for y in early + late])
    D = curve_distances(Y)
    t50 = [240, 260, 280, 600, 620, 640, 660, 680]
    assert list(group_curves(D, 2, order=t50)) == [0, 0, 0, 1, 1, 1, 1, 1]
    other = np.full_like(D, np.nan)
    other[0, 1] = other[1, 0] = 3.0
    both = combine_distances(D, other, weights=[1.0, 0.5])
    assert np.isclose(both[0, 1], np.hypot(D[0, 1], 1.5))
    assert np.isclose(both[0, 5], D[0, 5])            # judged on the first alone
    assert np.isnan(combine_distances(other, other)[0, 5])


def test_local_linear_interpolates_and_extends_a_plane():
    from pyDataOrg.analysis import local_linear
    rng = np.random.default_rng(0)
    X = rng.uniform([1, 90], [10, 110], size=(40, 2))
    y = 3.0 - 0.5 * X[:, 0] + 0.2 * (X[:, 1] - 100)
    value, info = local_linear(X, y, [5.0, 100.0], scale=[2.0, 5.0])
    assert abs(value - 0.5) < 1e-3 and info["outside"] == 0.0 and info["support"] > 3
    value, info = local_linear(X, y, [5.0, 85.0], scale=[2.0, 5.0])     # colder than all
    assert abs(value - (3.0 - 2.5 - 3.0)) < 0.05 and info["outside"] == 1.0
    assert np.isnan(local_linear(X[:1], y[:1], [5, 100], scale=1)[0])


def test_warp_moves_landmarks_where_asked():
    from pyDataOrg.analysis import warp_to
    t = np.linspace(0, 100, 1001)
    y = 1 / (1 + np.exp(-(t - 30) / 3))                       # half way at 30
    grid = np.linspace(0, 100, 501)
    moved = warp_to(t, y, [20, 30, 40], [40, 50, 60], grid)
    assert abs(np.interp(0.5, moved[np.isfinite(moved)], grid[np.isfinite(moved)]) - 50) < 0.5
    with pytest.raises(ValueError):
        warp_to(t, y, [30, 20], [1, 2], grid)


def test_spread_out_fills_the_gaps_the_taken_ones_leave():
    from pyDataOrg.analysis import spread_out
    x = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0])
    D = np.abs(x[:, None] - x[None, :])
    new = spread_out(D, 2, taken=[0, 4])
    assert 0 not in new and 4 not in new
    assert new[0] == 3            # farthest from both 0 and 10
    assert len(new) == 2
    assert spread_out(D, 10, taken=[0])[:1] == [5]
    assert len(spread_out(D, 10, taken=[0])) == 5
    assert spread_out(D, 3) == spread_out(D, 3, taken=())


def test_settle_time_is_when_a_trace_stays_near_its_end():
    from pyDataOrg.analysis import settle_time
    t = np.arange(0, 40.0, 1.0)
    y = 1.0 - np.exp(-t / 3.0)                 # within 5 % from t = 3·ln 20 ≈ 9.0
    assert settle_time(t, y, tol=0.05) == pytest.approx(9.0, abs=1.01)
    assert settle_time(t, y, tol=0.05, tail=3) <= 10.0
    flat = np.ones_like(t)
    assert settle_time(t, flat) == 0.0
    assert np.isnan(settle_time(t[:3], y[:3]))
    y[-1] = 5.0                                # still moving at the end
    assert np.isnan(settle_time(t, y, tail=3))
    smooth = 2.0 * (1.0 - np.exp(-t / 3.0))
    assert settle_time(t, smooth, tol=0.1, relative=False) == pytest.approx(9.0, abs=1.01)
