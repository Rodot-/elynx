"""Lensing wrapper, JWST follow-up and truth-only bands on the toy survey."""

import numpy as np
import pandas as pd
import pytest
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)

from elynx.models.factory import sample_lens
from elynx.simulate import SimContext, simulate_batch


def test_sample_lens(rng):
    out = sample_lens({}, 500, rng)
    assert set(np.unique(out["lens_nimg"])) <= {2, 4}
    mu = np.column_stack([out[f"lens_mu{k}"] for k in range(1, 5)])
    assert np.allclose(mu.sum(axis=1), out["lens_mu_tot"])
    assert np.all(out["lens_dt1"] == 0) and np.all(out["lens_dt_max"] >= 0)
    assert np.all(mu[out["lens_nimg"] == 2][:, 2:] == 0)


def test_lensed_flux_is_sum_of_images(ctx, rng):
    spec = ctx.spec
    spec.lens = {"enabled": True}
    state = spec.model.sample_parameters(
        given_args={
            "src": {
                "redshift": np.array([0.05]),
                "t0": np.array([0.0]),
                "distance": np.array([2.2e8]),
            }
        },
        num_samples=1,
    )
    p = {"lens_nimg": 2, "lens_mu1": 3.0, "lens_mu2": 1.0, "lens_dt1": 0.0, "lens_dt2": 10.0}
    t = np.array([0.0, 10.0, 20.0])
    f = np.array(["g"] * 3)
    pbs = ctx.surveys[0].passbands
    single = spec.model.evaluate_bandfluxes(pbs, t, f, state)
    lensed = spec.flux(pbs, t, f, state, p)
    expect = 3.0 * single + 1.0 * spec.model.evaluate_bandfluxes(pbs, t - 10.0, f, state)
    assert np.allclose(lensed, expect)
    spec.lens = None


def test_jwst_followup_and_truth_bands(ctx):
    from elynx.surveys.jwst import build_jwst, build_truth_bands

    jw = build_jwst(
        {
            "label": "JWST",
            "trigger_survey": "TOY",
            "delays_days": [5, 20],
            "jitter_days": 0.0,
            "filters": ["F070W", "F090W"],
            "bands": ["F070W", "F090W", "F115W"],
        }
    )
    euc = build_truth_bands({"label": "EUCLID", "svo": {"VIS": "Euclid/VIS.vis"}})
    ctx2 = SimContext(
        ctx.class_cfg, ctx.spec, ctx.surveys + [jw, euc], ctx.cfg, ctx.cosmo, ctx.zrange
    )
    out = simulate_batch(ctx2, 20, seed=3, id_offset=1)
    assert out["records"]
    for r in out["records"]:
        h, p = r["head"], r["phot"]
        assert h["FOLLOWUP_JWST"] == 1
        pj = p[p["SURVEY"] == "JWST"]
        assert h["NOBS_JWST"] == len(pj) == 4  # 2 epochs x 2 filters
        dt = np.sort(pj["MJD"].to_numpy()) - h["MJD_TRIGGER"]
        assert np.allclose(dt[[0, 2]], [5.0, 20.0], atol=0.05)
        g = r["grid"]
        assert {"TOY", "JWST", "EUCLID"} <= set(g["SURVEY"])
        assert "NOBS_EUCLID" not in h
        assert isinstance(pj, pd.DataFrame)


def test_bayesn_outside_template_wavelengths():
    """A very wide band can reach outside BayeSN's Hsiao template (1000-25000 A rest frame),
    where the template spline diverges and the host dust law (F99) fails below 1000 A. The SED
    must be 0 there, and inside the range exactly the upstream model's."""
    from lightcurvelynx.models.bayesn import BayesnModel

    from elynx.config import load_class_config
    from elynx.models.factory import build_model

    spec = build_model(load_class_config("SNIa-BayeSN"))
    m = spec.model
    st = m.sample_parameters(
        given_args={
            "src": {"redshift": 0.5, "t0": 0.0, "Amplitude": 1e-9, "theta": 0.0, "Av": 0.3}
        },
        num_samples=1,
    )
    t = np.array([0.0, 10.0, 30.0])
    w = np.array([800.0, 1000.0, 3000.0, 6000.0, 20000.0, 25000.0, 30000.0, 40000.0])
    f = m.compute_sed(t, w, st)
    assert np.all(np.isfinite(f))
    assert np.all(f[:, [0, 6, 7]] == 0)
    assert np.array_equal(f[:, 1:6], BayesnModel.compute_sed(m, t, w[1:6], st))
    assert np.all(np.isfinite(m.compute_sed_with_extrapolation(t, w, st)))


@pytest.mark.slow
def test_bayesn_phase_range_no_divergence():
    """LightCurveLynx's BayeSN evaluates its W spline to phase 85, far past the M20 knots
    (-10..40), where the blue SED diverges (>1e40 nJy).  The elynx wrapper clamps the phase
    range and lets the time extrapolation fade the flux instead."""
    from elynx.config import load_class_config
    from elynx.models.factory import build_model

    spec = build_model(load_class_config("SNIa-BayeSN"))
    m = spec.model
    assert (m.minphase(), m.maxphase()) == (-10.0, 40.0)
    st = m.sample_parameters(
        given_args={
            "src": {"redshift": 1.1, "t0": 0.0, "Amplitude": 1e-9, "theta": 0.0, "Av": 0.0}
        },
        num_samples=1,
    )
    w = np.array([3000.0, 3600.0, 5000.0])
    f = m.compute_sed_with_extrapolation(np.array([0.0, 40.0, 60.0, 85.0, 200.0]), w, st)
    assert np.all(np.isfinite(f)) and np.all(f >= 0)
    assert np.all(f[2:] <= f[1] * 1.0001)  # monotonic fade after the last phase
    assert np.all(f[3:] < f[1])
