import numpy as np
import pytest
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx.models.factory import asym_gauss, sample_host_av
from elynx.simulate import find_trigger


def test_maglim_table_reproduces_5sigma(toy_obs_table):
    """A point source at the 5-sigma limiting magnitude must have S/N = 5."""
    idx = np.arange(10)
    flux = np.full(10, 10 ** (-0.4 * (24.0 - 31.4)))  # nJy at maglim
    err = PoissonFluxNoiseModel().compute_flux_error(flux, obs_table=toy_obs_table, indices=idx)
    assert np.allclose(flux / err, 5.0, rtol=1e-3)


def test_find_trigger():
    t = np.array([1.0, 1.01, 3.0, 5.0])
    assert (
        find_trigger(t, np.array([True, True, False, False]), 2, 0.02) is None
    )  # too close in time
    assert find_trigger(t, np.array([True, True, True, False]), 2, 0.02) == 3.0
    assert find_trigger(t, np.array([False, True, False, False]), 1, 0.02) == 1.01
    assert find_trigger(t, np.zeros(4, bool), 1, 0.0) is None


def test_asym_gauss_bounds(rng):
    x = asym_gauss(rng, 20000, 0.0, 1.5, 0.2, -3, 2)
    assert x.min() >= -3 and x.max() <= 2
    assert np.mean(x < 0) > 0.8  # wide low side


@pytest.mark.parametrize(
    "kw", [{"tau": 0.4}, {"wv07": True}, {"tau": 1.7, "sigma": 0.6, "ratio": 4.0}]
)
def test_host_av_distribution(rng, kw):
    av = sample_host_av(rng, 5000, av_max=3.0, **kw)
    assert av.min() >= 0 and av.max() <= 3.0
    assert 0.0 < np.median(av) < 1.5


def test_host_av_zero():
    assert np.all(sample_host_av(np.random.default_rng(0), 10) == 0)
