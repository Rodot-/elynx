"""Settings for training data: tempered sizes, mixed redshifts, common time span, spec-z errors."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from test_add_survey import PROV, _aug_ctx
from test_rates import COSMO, IA
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)

from elynx.augment import augment_chunk
from elynx.config import load_config
from elynx.io import read_chunk, write_chunk
from elynx.pipeline import class_sizes, compat_value, fingerprint, training_settings
from elynx.rates import RedshiftSampler, tempered_yields
from elynx.simulate import simulate_batch


def test_tempered_yields():
    y = {"a": 10000.0, "b": 100.0, "c": 0.0}
    t = tempered_yields(y, 0.5)
    assert np.isclose(t["a"] / t["b"], 10) and t["c"] == 0
    assert np.isclose(tempered_yields(y, 0.0)["a"], tempered_yields(y, 0.0)["b"])
    g = tempered_yields({"a": 80.0, "b": 20.0, "c": 400.0}, 0.5, {"a": 1, "b": 1, "c": 2})
    assert np.isclose((g["a"] + g["b"]) / g["c"], 0.5)  # sqrt(100) / sqrt(400)


def test_tempered_class_sizes():
    cfg = {
        "class_sizes": {
            "mode": "tempered",
            "power": 0.5,
            "group_by": "classid",
            "n_total": 10000,
            "min_per_class": 100,
            "max_per_class": 8000,
        }
    }
    cl = ["SNIa-SALT3", "SNIa-SALT2", "TDE"]
    s = class_sizes(
        cfg,
        cl,
        lambda need: {
            c: {"n_obs_per_yr": v} for c, v in zip(cl, (5000.0, 5000.0, 100.0), strict=True)
        },
    )
    assert abs(sum(s.values()) - 10000) <= 2 and np.isclose(
        (s[cl[0]] + s[cl[1]]) / s["TDE"], 10, rtol=0.01
    )


def test_mixture_sampler(rng):
    s = RedshiftSampler((0.0, 1.0), IA, COSMO, mode="mixture", uniform_fraction=0.5)
    z = s.sample(80000, rng)
    w = s.weight(z)
    assert abs(w.mean() - 1) < 0.02
    zr = np.trapezoid(s.zgrid * s.pdf, s.zgrid)
    assert np.isclose(np.average(z, weights=w), zr, rtol=0.02)
    assert np.isclose(z.mean(), 0.5 * 0.5 + 0.5 * zr, rtol=0.02)


def test_off_by_default_and_preset():
    assert training_settings(load_config(None, {})) is None
    for run in ("final_10k", "train_02", "train_03"):
        assert training_settings(load_config(f"configs/runs/{run}.yaml", {})) is None
    cfg = load_config("configs/runs/training.yaml", {})
    t = training_settings(cfg)
    assert t["baseline_days"] == [-365, 365] and t["safe_columns"] and t["template_key"]
    assert compat_value({}, "training") is None  # datasets made before the settings
    assert compat_value(fingerprint(cfg), "training") == t  # stored fingerprint


@pytest.fixture
def base_ctx(ctx):
    ctx.cfg["window"] = {"baseline_days": [-200, 250], "random_offset_days": 30}
    ctx.cfg["truth"]["template_key"] = True
    return ctx


def test_baseline_window(base_ctx):
    recs = simulate_batch(base_ctx, 20, seed=3, id_offset=1)["records"]
    assert len(recs) > 5
    for r in recs:
        h, p = r["head"], r["phot"]
        assert np.isclose(h["SIM_WINDOW_HI"] - h["SIM_WINDOW_LO"], 450)
        assert p["MJD"].between(h["SIM_WINDOW_LO"], h["SIM_WINDOW_HI"]).all()
        assert abs((h["SIM_WINDOW_LO"] + 200) - h["SIM_PEAKMJD"]) <= 30 + 1e-6
        assert h["SIM_TEMPLATE_KEY"] in ("TOY:0", "TOY:1")
        early = p[p["MJD"] < h["SIM_T0"] - 60 * (1 + h["SIM_REDSHIFT_CMB"])]
        assert (early["SIM_FLUXCAL_TRUE"] == 0).all()  # nothing before the event


def test_add_survey_keeps_baseline(base_ctx, tmp_path):
    recs = simulate_batch(base_ctx, 12, seed=21, id_offset=500)["records"]
    write_chunk(recs, tmp_path / "V", "V-0001", "both", PROV)
    toy2 = dataclasses.replace(base_ctx.surveys[0], name="TOY2", meta={})
    augment_chunk(_aug_ctx(base_ctx, toy2), tmp_path / "V", "V-0001")
    ch = read_chunk(tmp_path / "V", "V-0001")
    h = ch["head"].set_index("SNID")
    p = ch["phot"][ch["phot"]["SURVEY"] == "TOY2"]
    assert (
        len(p)
        and (p["MJD"].to_numpy() >= h["SIM_WINDOW_LO"].reindex(p["SNID"]).to_numpy() - 1e-6).all()
    )
    assert (p["MJD"].to_numpy() <= h["SIM_WINDOW_HI"].reindex(p["SNID"]).to_numpy() + 1e-6).all()


class _Hosts:
    def draw(self, z, ra, dec, rng, weighting):
        n = len(z)
        return pd.DataFrame(
            {
                "HOSTGAL_MAG_r": np.full(n, 20.0),
                "HOSTGAL_PHOTOZ": z + 0.02,
                "HOSTGAL_PHOTOZ_ERR": np.full(n, 0.02),
                "HOSTGAL_OBJID": np.arange(n),
                "HOSTGAL_ZTRUE_LIB": z,
            }
        )


@pytest.mark.parametrize("safe", [False, True])
def test_specz_errors_and_safe_columns(ctx, safe):
    ctx.hosts = _Hosts()
    ctx.cfg["hosts"] = {
        "specz": {"mag_limit": 22.5, "efficiency": 0.5, **({"scatter": 1e-3} if safe else {})},
        "safe_columns": safe,
    }
    h = pd.DataFrame([r["head"] for r in simulate_batch(ctx, 60, seed=4, id_offset=1)["records"]])
    sp = h[h["HOSTGAL_SPECZ"] > 0]
    d = sp["HOSTGAL_SPECZ"] - sp["SIM_REDSHIFT_CMB"]
    if not safe:  # unchanged behaviour
        assert (d == 0).all() and "HOSTGAL_OBJID" in h and "REDSHIFT_FINAL_SOURCE" not in h
        return
    assert (d != 0).all() and 3e-4 < d.std() < 3e-3
    assert (sp["REDSHIFT_FINAL"] == sp["HOSTGAL_SPECZ"]).all() and (
        sp["REDSHIFT_FINAL_SOURCE"] == "specz"
    ).all()
    rest = h[h["HOSTGAL_SPECZ"] < 0]
    assert (rest["REDSHIFT_FINAL_SOURCE"] == "photoz").all() and np.allclose(
        rest["REDSHIFT_FINAL"], rest["HOSTGAL_PHOTOZ"]
    )
    assert {"SIM_HOST_ZLIB", "SIM_HOST_OBJID"} <= set(h) and not {
        "HOSTGAL_OBJID",
        "HOSTGAL_ZTRUE_LIB",
    } & set(h)
