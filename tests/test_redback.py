"""redback template libraries (skipped when redback is not installed)."""

import numpy as np
import pytest

from elynx.config import load_class_config
from elynx.models.redback_lib import draw_prior

CLASSES = [
    "SNIbn-CSM",
    "SNIcn-CSM",
    "SLSN-I-Magnetar",
    "SLSN-II-CSM",
    "SLSN-II-Magnetar",
    "FBOT-Magnetar",
    "LFBOT-Magnetar",
    "SNIIb-ShockCooling",
    "SNIb-CSMShock",
    "GRB-Afterglow",
]


def test_draw_prior(rng):
    assert np.all(draw_prior(2, 5, rng) == 2.0)
    for p, lo, hi in [
        ({"uniform": [1, 2]}, 1, 2),
        ({"loguniform": [1e-3, 1]}, 1e-3, 1),
        ({"cosuniform": [0.0, 0.4]}, 0, 0.4),
        ({"normal": {"mean": 0, "sigma": 5, "range": [-1, 1]}}, -1, 1),
        ({"lognormal": {"median": 2, "sigma_dex": 1, "range": [1, 3]}}, 1, 3),
    ]:
        x = draw_prior(p, 2000, rng)
        assert x.min() >= lo and x.max() <= hi
    with pytest.raises(ValueError):
        draw_prior({"nope": [0, 1]}, 1, rng)


def test_isotropic_angle_prior(rng):
    x = draw_prior({"cosuniform": [0.0, 0.4]}, 40000, rng)
    assert abs(np.cos(x).mean() - 0.5 * (1 + np.cos(0.4))) < 1e-3


@pytest.mark.parametrize("cname", CLASSES)
def test_small_library(cname):
    pytest.importorskip("redback")
    from elynx.models.redback_lib import library_from_redback

    m = {**load_class_config(cname)["model"], "n_templates": 4, "n_phases": 60, "n_waves": 25}
    a = library_from_redback(m, cname, use_cache=False)
    b = library_from_redback(m, cname, use_cache=False)
    assert len(a) == 4 and np.array_equal(np.array(a.fluxes), np.array(b.fluxes))  # reproducible
    assert np.isfinite(np.array(a.fluxes)).all() and (np.array(a.fluxes) >= 0).all()
    lo, hi = m["peak_absmag_range"]
    assert ((a.peak_absmag_b >= lo - 0.01) & (a.peak_absmag_b <= hi + 0.01)).all()
    for par in m["priors"]:
        assert par in a.params


def test_rest_frame_flux_is_inverse_square():
    """Our 10 pc evaluation must agree with redback's own flux at a real cosmological distance."""
    redback = pytest.importorskip("redback")
    from astropy.cosmology import Planck18

    from elynx.models.redback_lib import _evaluate

    f = redback.model_library.all_models_dict["basic_magnetar_powered"]
    p = dict(
        p0=3.0,
        bp=1.0,
        mass_ns=1.4,
        theta_pb=1.5,
        mej=5.0,
        vej=1e4,
        kappa=0.1,
        kappa_gamma=0.1,
        temperature_floor=6000.0,
    )
    w, ph, z = np.array([3000.0, 5000.0, 8000.0]), np.array([10.0, 30.0, 60.0]), 0.1
    ours = _evaluate(f, "basic_magnetar_powered", p, ph, w, {})
    o = f(ph, redshift=z, output_format="spectra", lambda_array=w * (1 + z), **p)
    theirs = np.array(
        [np.interp(ph * (1 + z), o.time, np.asarray(o.spectra.value)[:, j]) for j in range(3)]
    ).T
    d = Planck18.luminosity_distance(z).to_value("pc")
    ratio = theirs * (1 + z) * (d / 10) ** 2 / ours
    assert np.allclose(ratio, 1.0, rtol=0.02), ratio


def test_uv_cutoff():
    pytest.importorskip("redback")
    from elynx.models.redback_lib import library_from_redback

    m = {
        **load_class_config("SLSN-I-Magnetar")["model"],
        "n_templates": 2,
        "n_phases": 30,
        "n_waves": 20,
    }
    a = library_from_redback(m, "x", use_cache=False)
    b = library_from_redback({**m, "uv_cutoff": None}, "x", use_cache=False)
    w = a.waves[0]
    ok = b.fluxes[0] > 1e-20
    expect = np.broadcast_to(np.minimum(w / 3000.0, 1.0), ok.shape)
    assert np.allclose((a.fluxes[0][ok] / b.fluxes[0][ok]), expect[ok], rtol=1e-4)
