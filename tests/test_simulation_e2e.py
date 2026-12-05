"""End-to-end simulation tests on a toy survey and a toy SED library (no downloads)."""

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx.config import load_config
from elynx.io import write_model_dir
from elynx.models import factory
from elynx.models.templates import TemplateLibrary
from elynx.simulate import NJY_TO_FLUXCAL, SimContext, simulate_batch
from elynx.surveys.base import SurveySetup


def box(lo, hi):
    w = np.arange(lo - 100, hi + 100, 5.0)
    return np.column_stack([w, ((w >= lo) & (w <= hi)).astype(float)])


@pytest.fixture
def toy_survey(toy_obs_table):
    pbs = PassbandGroup(
        given_passbands=[
            Passband(box(4000, 5500), "TOY", "g"),
            Passband(box(5500, 7000), "TOY", "r"),
        ]
    )
    return SurveySetup(
        name="TOY",
        obstable=toy_obs_table,
        passbands=pbs,
        noise_model=PoissonFluxNoiseModel(),
        location_free=True,
        field_weights={"all": 1.0},
    )


@pytest.fixture
def toy_library():
    """Two flat-spectrum templates with a Gaussian light curve peaking at phase 0, M ~ -19."""
    phases = np.arange(-30.0, 100.0, 1.0)
    waves = np.arange(1000.0, 12000.0, 50.0)
    fnu_10pc = 10 ** (-0.4 * (-19.0 + 48.6))  # erg/s/cm2/Hz
    flam = fnu_10pc * 2.99792458e18 / waves**2
    lc = np.exp(-0.5 * (phases / 15.0) ** 2)[:, None]
    flux = [lc * flam[None, :], 0.5 * lc * flam[None, :]]
    params = pd.DataFrame({"file": ["a", "b"], "PAR": [1.0, 2.0]})
    lib = TemplateLibrary("TOY", [phases] * 2, [waves] * 2, flux, params)
    lib.compute_peak_absmag()
    return lib


@pytest.fixture
def ctx(toy_survey, toy_library, monkeypatch):
    monkeypatch.setattr("elynx.models.templates.load_library", lambda *a, **k: toy_library)
    ccfg = {
        "name": "TOY",
        "gentype": 99,
        "classid": 9999,
        "window_rest": [-40, 120],
        "model": {"kind": "simsed", "path": "unused"},
        "host_dust": {"tau": 0.3},
    }
    spec = factory.build_model(ccfg)
    cfg = load_config(
        overrides={
            "hosts.enabled": False,
            "sky.dec_min": -90,
            "sky.dec_max": 90,
            "trigger.surveys": "any",
        }
    )
    return SimContext(ccfg, spec, [toy_survey], cfg, FlatLambdaCDM(70, 0.3), (0.01, 0.1))


def test_template_peak_absmag(toy_library):
    assert np.allclose(toy_library.peak_absmag_b, [-19.0, -19.0 + 2.5 * np.log10(2)], atol=0.02)


def test_batch_detections_and_truth(ctx):
    out = simulate_batch(ctx, 20, seed=3, id_offset=1)
    recs = out["records"]
    assert len(recs) + out["n_trigger_fail"] == 20
    assert len(recs) > 10  # bright, nearby: nearly all trigger
    r = recs[0]
    p = r["phot"]
    # detections carry PHOTFLAG 4096, exactly one first-detection flag (6144)
    assert ((p["PHOTFLAG"] & 2048) > 0).sum() == 1
    assert (
        p.loc[p["PHOTFLAG"] >= 4096, "FLUXCAL"] / p.loc[p["PHOTFLAG"] >= 4096, "FLUXCALERR"]
    ).min() >= 5.0 - 1e-9
    # half-day grid: spacing 0.5 d, spans the light curve, and agrees with flux_true at obs times
    from elynx.io import expand_grid

    g = expand_grid(r["grid"])
    assert len(r["grid"]) == 2  # one compact row per band
    gg = g[g["BAND"] == "g"]
    assert np.allclose(np.diff(gg["MJD"]), 0.5)
    assert gg["MJD"].min() <= p["MJD"].min() and gg["MJD"].max() >= p["MJD"].max()
    pg = p[p["BAND"] == "g"]
    interp = np.interp(pg["MJD"], gg["MJD"], gg["SIM_FLUXCAL_TRUE"])
    assert np.allclose(interp, pg["SIM_FLUXCAL_TRUE"], rtol=0.05, atol=0.5)
    # SIM_MAGOBS consistent with true flux
    ok = pg["SIM_FLUXCAL_TRUE"] > 0
    assert np.allclose(
        27.5 - 2.5 * np.log10(pg.loc[ok, "SIM_FLUXCAL_TRUE"]), pg.loc[ok, "SIM_MAGOBS"], atol=1e-6
    )
    h = r["head"]
    assert h["NOBS"] == len(p) and h["TRIGGER_TOY"] == 1 and "SIM_host_ebv" in h


def test_pre_post_detection_window(ctx):
    ctx.cfg["window"] = {"pre_detection_days": 10.0, "post_detection_days": 20.0}
    out = simulate_batch(ctx, 10, seed=5, id_offset=1)
    for r in out["records"]:
        p, h = r["phot"], r["head"]
        assert p["MJD"].min() >= h["MJD_DETECT_FIRST"] - 10.0 - 1e-9
        assert p["MJD"].max() <= h["MJD_DETECT_LAST"] + 20.0 + 1e-9


def test_true_flux_scales_with_distance(ctx):
    """Noiseless flux follows the inverse-square law with luminosity distance (no dust)."""
    spec = ctx.spec
    z = np.array([0.02, 0.04])
    d = ctx.cosmo.luminosity_distance(z).to_value("pc")
    given = {
        "ra": np.zeros(2),
        "dec": np.zeros(2),
        "redshift": z,
        "t0": np.zeros(2),
        "distance": d,
        "mwebv": np.zeros(2),
        "host_ebv": np.zeros(2),
        "selected_template": np.array([0, 0]),
        "mag_offset": np.zeros(2),
    }
    st = spec.model.sample_parameters(given_args={factory.LABEL: given}, num_samples=2)
    f = [
        spec.model.evaluate_bandfluxes(
            ctx.surveys[0].passbands, np.array([0.0]), np.array(["r"]), s
        )[0]
        for s in st
    ]
    # inverse square law, plus (1+z) bandwidth compression of a flat-fnu source
    expected = (d[0] / d[1]) ** 2 * (1 + z[1]) / (1 + z[0])
    assert np.isclose(f[1] / f[0], expected, rtol=0.02)
    # absolute calibration: m = M + mu - 2.5 log10(1+z) for a flat f_nu spectrum
    mu = 5 * np.log10(d[0] / 10)
    m = 31.4 - 2.5 * np.log10(f[0])
    assert np.isclose(m, -19.0 + mu - 2.5 * np.log10(1 + z[0]), atol=0.03)


def test_io_round_trip(ctx, tmp_path):
    from astropy.io import fits

    out = simulate_batch(ctx, 15, seed=7, id_offset=100)
    recs = out["records"]
    write_model_dir(recs, tmp_path / "M", "V_M", "both", per_file=5, readme={"x": 1})
    heads = sorted((tmp_path / "M").glob("*_HEAD.FITS.gz"))
    assert len(heads) == int(np.ceil(len(recs) / 5))
    h = fits.getdata(heads[0], 1)
    p = fits.getdata(str(heads[0]).replace("HEAD", "PHOT"), 1)
    for row in h:
        lo, hi = row["PTROBS_MIN"] - 1, row["PTROBS_MAX"] - 1
        assert hi - lo + 1 == row["NOBS"]
        assert p["MJD"][hi + 1] == -777.0  # separator after each light curve
        assert np.all(p["MJD"][lo : hi + 1] > 0)
    hp = pd.read_parquet(tmp_path / "M" / "parquet" / "V_M-0001_HEAD.parquet")
    pp = pd.read_parquet(tmp_path / "M" / "parquet" / "V_M-0001_PHOT.parquet")
    assert len(pp) == hp["NOBS"].sum() and set(pp["SNID"]) == set(hp["SNID"])
    gp = pd.read_parquet(tmp_path / "M" / "parquet" / "V_M-0001_TRUEGRID.parquet")
    assert set(gp["BAND"]) == {"g", "r"}
    assert all(len(a) == n for a, n in zip(gp["SIM_FLUXCAL_TRUE"], gp["NGRID"], strict=True))
    gf = fits.getdata(str(heads[0]).replace("HEAD", "TRUEGRID"), 1)
    assert len(gf["SIM_FLUXCAL_TRUE"][0]) == gf["NGRID"][0]
    assert (tmp_path / "M" / "V_M.DUMP").read_text().count("\nSN: ") == len(recs)
    assert np.isclose(NJY_TO_FLUXCAL * 10 ** (-0.4 * (27.5 - 31.4)), 1.0)
