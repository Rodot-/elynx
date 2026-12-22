"""Building SED templates straight from their grid (issue #41) gives the same templates."""

import numpy as np
import pytest
from lightcurvelynx.models.sed_template_model import SEDTemplate

from elynx.models.templates import grid_sed_template


def _grid(rng, n_ph=40, n_wv=60):
    ph = np.sort(rng.uniform(-20, 80, n_ph))
    wv = np.sort(rng.uniform(1000, 25000, n_wv))
    return ph, wv, rng.lognormal(0, 2, (n_ph, n_wv))


def _three_column(ph, wv, fl):
    """The reference: LightCurveLynx's own three-column constructor (same in 0.8.5 and later)."""
    cols = np.column_stack([np.repeat(ph, len(wv)), np.tile(wv, len(ph)), fl.ravel()])
    return SEDTemplate(cols, interpolation_type="linear", periodic=False)


def test_same_values_as_lightcurvelynx():
    rng = np.random.default_rng(4)
    ph, wv, fl = _grid(rng)
    slow = _three_column(ph, wv, fl)
    fast = grid_sed_template(ph, wv, fl)
    for attr in ("phases", "wavelengths", "times"):
        assert np.array_equal(getattr(slow, attr), getattr(fast, attr))
    assert fast.baseline is None and fast.period is None and not fast.is_periodic
    # read by evaluate_sed from LightCurveLynx PR #1123 on (after 0.8.5)
    assert getattr(fast, "baseline_interp", None) is None
    t = np.unique(np.concatenate([rng.uniform(-40, 100, 300), ph]))
    w = np.unique(np.concatenate([rng.uniform(500, 30000, 400), wv]))
    assert np.array_equal(slow.evaluate_sed(t, w), fast.evaluate_sed(t, w))


def test_unsorted_and_repeated_axes_are_sorted():
    rng = np.random.default_rng(5)
    ph, wv, fl = _grid(rng, 6, 8)
    ph[3] = ph[2]  # a repeated phase: the first is kept
    order = rng.permutation(len(wv))
    t = np.linspace(-30, 90, 50)
    w = np.linspace(800, 26000, 70)
    with pytest.warns(UserWarning, match="Duplicate"):
        slow = _three_column(ph, wv[order], fl[:, order])
    with pytest.warns(UserWarning, match="Duplicate"):
        fast = grid_sed_template(ph, wv[order], fl[:, order])
    assert np.array_equal(slow.evaluate_sed(t, w), fast.evaluate_sed(t, w))


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="shape"):
        grid_sed_template(np.arange(3.0), np.arange(4.0), np.zeros((4, 3)))


@pytest.mark.parametrize("law,rv", [("F99", 3.1), ("CCM89", 2.7)])
def test_cached_dust_curve_gives_the_same_extinction(law, rv):
    from elynx.models.factory import ClippedExtinctionEffect

    rng = np.random.default_rng(1)
    eff = ClippedExtinctionEffect(law, ebv=0.0, frame="rest", r_v=rv, backend="dust_extinction")
    w = np.linspace(500, 40000, 2000)
    wc = np.clip(w, eff.wave_min, eff.wave_max)
    for ebv in (0.01, 0.37, np.float64(1.2)):
        flux = rng.lognormal(size=(4, len(w)))
        ones = np.ones((1, len(wc)))
        want = flux * eff._extinction_wrapper.apply(ones, wavelengths=wc, ebv=ebv)
        for _ in range(2):  # computed, then from the cache
            assert np.array_equal(eff.apply(flux, wavelengths=w, ebv=ebv), want)
    assert eff.apply(flux, wavelengths=w, ebv=0.0) is flux
