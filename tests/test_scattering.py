"""In-situ SAXS numbers on spheres of known size."""
import numpy as np

from pyDataOrg.analysis import guinier, guinier_series, invariant, sphere_intensity, window_mean


Q = np.linspace(0.002, 0.3, 600)          # 1/Å


def test_guinier_finds_a_spheres_radius_of_gyration():
    R = 60.0                                # Å
    y = 3.0 * sphere_intensity(Q, R)
    rg, i0, n = guinier(Q, y)
    assert abs(rg - np.sqrt(3 / 5) * R) / (np.sqrt(3 / 5) * R) < 0.02
    assert abs(i0 / y[0] - 1) < 0.05 and n >= 5
    rgs, _ = guinier_series(Q, np.vstack([sphere_intensity(Q, r) for r in (30, 50, 70)]))
    assert np.all(np.diff(rgs) > 0)


def test_guinier_says_nan_when_it_cannot():
    assert np.isnan(guinier(Q, np.ones_like(Q))[0])           # flat: no size
    assert np.isnan(guinier(Q[:3], np.exp(-Q[:3]))[0])          # too few points


def test_invariant_follows_the_amount_not_the_size():
    a = invariant(Q, sphere_intensity(Q, 40.0) * 40.0 ** -3)
    b = invariant(Q, 2 * sphere_intensity(Q, 40.0) * 40.0 ** -3)
    assert abs(b / a - 2) < 1e-9
    assert np.isnan(invariant(Q, np.full_like(Q, np.nan))[0])
    assert window_mean(Q, np.vstack([np.ones_like(Q), 2 * np.ones_like(Q)]), 0.01, 0.02).tolist() \
        == [1.0, 2.0]
