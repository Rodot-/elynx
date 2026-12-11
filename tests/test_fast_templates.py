"""Building SED templates straight from their grid (issue #41) gives the same templates."""

import numpy as np
import pytest
from lightcurvelynx.models.sed_template_model import SEDTemplate

from elynx.models.templates import grid_sed_template


def _grid(rng, n_ph=40, n_wv=60):
    ph = np.sort(rng.uniform(-20, 80, n_ph))
    wv = np.sort(rng.uniform(1000, 25000, n_wv))
    return ph, wv, rng.lognormal(0, 2, (n_ph, n_wv))


def test_same_values_as_from_components():
    rng = np.random.default_rng(4)
    ph, wv, fl = _grid(rng)
    slow = SEDTemplate.from_components(ph, wv, fl, interpolation_type="linear", periodic=False)
    fast = grid_sed_template(ph, wv, fl)
    for attr in ("phases", "wavelengths", "times"):
        assert np.array_equal(getattr(slow, attr), getattr(fast, attr))
    assert fast.baseline is None and fast.period is None and not fast.is_periodic
    t = np.unique(np.concatenate([rng.uniform(-40, 100, 300), ph]))
    w = np.unique(np.concatenate([rng.uniform(500, 30000, 400), wv]))
    assert np.array_equal(slow.evaluate_sed(t, w), fast.evaluate_sed(t, w))


def test_unsorted_axes_fall_back_to_from_components():
    rng = np.random.default_rng(5)
    ph, wv, fl = _grid(rng, 6, 8)
    ph[3] = ph[2]  # a repeated phase
    t = np.linspace(-30, 90, 50)
    w = np.linspace(800, 26000, 70)
    slow = SEDTemplate.from_components(ph, wv, fl, interpolation_type="linear", periodic=False)
    assert np.array_equal(slow.evaluate_sed(t, w), grid_sed_template(ph, wv, fl).evaluate_sed(t, w))


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="shape"):
        grid_sed_template(np.arange(3.0), np.arange(4.0), np.zeros((4, 3)))
