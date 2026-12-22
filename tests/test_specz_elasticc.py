"""ELAsTiCC-like spec-z model (``hosts.specz.model: elasticc``, issue #135)."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)
from test_training_settings import _Hosts

import elynx
import elynx.specz as sz
from elynx.simulate import simulate_batch


def _tables(host=1.0, spec=0.0):
    """Flat efficiency tables (same value everywhere)."""
    flat = (np.array([0.0, 100.0]), np.array([1.0, 1.0]))
    return {
        "host_wfd": (flat[0], flat[1] * host),
        "host_ddf": (flat[0], flat[1] * host),
        "spec": (flat[0], flat[1] * spec),
    }


def test_read_eff_table(tmp_path):
    p = tmp_path / "eff.TEXT"
    p.write_text(
        "DOCUMENTATION:\n  NOTES: x\nDOCUMENTATION_END:\n#  z eff\n"
        "HOSTEFF:  0.10  0.50   # comment\nHOSTEFF: 0.00 1.0\n\nNVAR: 2\nHOSTEFF: 0.30 0.0\n"
    )
    x, e = sz.read_eff_table(p)
    assert x.tolist() == [0.0, 0.1, 0.3] and e.tolist() == [1.0, 0.5, 0.0]
    # linear between rows, flat past the ends; NaN gives 0
    got = sz.table_eff((x, e), np.array([0.05, 0.2, -1.0, 9.0, np.inf, np.nan]))
    assert np.allclose(got, [0.75, 0.25, 1.0, 0.0, 0.0, 0.0])


def test_real_tables_match_the_published_values():
    folder = elynx.DATA_DIR / "plasticc_searcheff"
    if not all((folder / f).exists() for f in sz.EFF_FILES.values()):
        pytest.skip("PLAsTiCC efficiency files not downloaded")
    t = sz.eff_tables(str(folder))
    wfd = float(sz.table_eff(t["host_wfd"], np.array([0.125]))[0])
    assert np.isclose(wfd, (0.0719 + 0.0730) / 2)  # halfway between the 0.10 and 0.15 rows
    assert sz.table_eff(t["host_wfd"], np.array([0.01, 1.5])).tolist() == [1.0, 0.0]
    assert np.isclose(sz.table_eff(t["host_ddf"], np.array([0.3]))[0], 0.808880)
    assert sz.table_eff(t["spec"], np.array([18.0, 30.0])).tolist() == [1.0, 0.0]


def test_deep_fields_by_position():
    ra0, dec0 = sz.LSST_DDF_CENTRES["COSMOS"]
    got = sz.in_ddf_position(
        np.array([ra0, ra0 + 1.7 / np.cos(np.radians(dec0)), ra0 + 2.0, 200.0]),
        np.array([dec0, dec0, dec0, -30.0]),
    )
    assert got.tolist() == [True, True, False, False]
    assert sz.in_ddf_position(np.array([ra0 + 2.0]), np.array([dec0]), radius=2.5).tolist() == [
        True
    ]


def test_visits_per_day():
    assert sz.lsst_visits_per_day(np.array([])) == 0.0
    assert sz.lsst_visits_per_day(np.arange(0.0, 100.0, 0.5)) == pytest.approx(200 / 99.5)
    assert sz.lsst_visits_per_day(np.array([5.0, 5.01, 5.02])) == 3.0  # span at least a day


def test_peak_mag_from_grid():
    grid = pd.DataFrame(
        {
            "SURVEY": ["LSST", "LSST", "ZTF"],
            "BAND": ["i", "r", "i"],
            "SIM_FLUXCAL_TRUE": [np.array([0.0, 1000.0, 10.0]), np.array([1e6]), np.array([1e6])],
        }
    )
    assert sz.peak_mag_from_grid(grid) == pytest.approx(20.0)  # 27.5 - 2.5 log10(1000)
    assert sz.peak_mag_from_grid(grid.iloc[1:]) == np.inf
    assert sz.peak_mag_from_grid(None) == np.inf


def test_class_factors():
    s = sz.elasticc_settings({})
    assert sz.spec_confirm_factor("SNIa-03fg", 2222, {}, s) == 0.003  # broad group: SN Ia
    assert sz.spec_confirm_factor("LRN", 2244, {}, s) == 0.0  # ILOT: never, as ELAsTiCC
    assert sz.spec_confirm_factor("KN-GW", 2232, {}, s) == 1.0
    assert sz.spec_confirm_factor("X", 9999, {}, s) == sz.DEFAULT_SPEC_SCALE
    assert sz.spec_confirm_factor("LRN", 2244, {"spec_confirm_factor": 0.05}, s) == 0.05
    s2 = sz.elasticc_settings({"class_factors": {"LRN": 0.5}})
    assert sz.spec_confirm_factor("LRN", 2244, {"spec_confirm_factor": 0.05}, s2) == 0.5
    with pytest.raises(ValueError, match="ddf_by"):
        sz.elasticc_settings({"ddf_by": "both"})


def test_draw():
    s = sz.elasticc_settings({})
    rng = np.random.default_rng(0)
    out = sz.elasticc_draw(rng, 0.3, True, False, 20.0, 1.0, s, _tables(host=0.0, spec=1.0))
    assert out["confirmed"] and not out["host_specz"] and out["z"] == 0.3 and out["z_err"] == 1e-4
    out = sz.elasticc_draw(rng, 0.3, False, False, 20.0, 0.0, s, _tables(host=1.0, spec=1.0))
    assert out == {"confirmed": False, "host_specz": False, "z": None, "z_err": None}  # no host
    s_off = {**s, "spec_confirm": False, "scatter": 0.01}
    out = sz.elasticc_draw(rng, 0.3, True, True, 20.0, 1.0, s_off, _tables(host=1.0, spec=1.0))
    assert not out["confirmed"] and out["host_specz"] and np.isclose(out["z_err"], 0.013)
    # the same object's own numbers give the same answer
    a = sz.elasticc_draw(sz.elasticc_rng(1, "TDE", 7), 0.2, True, False, 19.0, 0.2, s,
                         _tables(0.5, 0.5))  # fmt: skip
    b = sz.elasticc_draw(sz.elasticc_rng(1, "TDE", 7), 0.2, True, False, 19.0, 0.2, s,
                         _tables(0.5, 0.5))  # fmt: skip
    assert a == b


@pytest.mark.parametrize("host,spec", [(1.0, 0.0), (0.0, 1.0)])
def test_simulation_elasticc(ctx, monkeypatch, host, spec):  # noqa: F811
    monkeypatch.setattr(sz, "eff_tables", lambda data_dir=None: _tables(host, spec))
    ctx.hosts = _Hosts()
    name = ctx.class_cfg["name"]
    ctx.cfg["hosts"] = {
        "safe_columns": True,
        "specz": {"model": "elasticc", "class_factors": {name: 1.0}},
    }
    recs = simulate_batch(ctx, 30, seed=4, id_offset=1)["records"]
    h = pd.DataFrame([r["head"] for r in recs])
    assert {"SIM_LSST_DDF", "SIM_SPEC_CONFIRMED", "SIM_PEAKMAG_LSST_i"} <= set(h.columns)
    assert (h["SIM_PEAKMAG_LSST_i"] == np.inf).all()  # the toy survey is not LSST
    z_true = h["SIM_REDSHIFT_CMB"].to_numpy()
    if host:  # every host gets its redshift; nothing is classified from a spectrum
        assert (h["HOSTGAL_SPECZ"] > 0).all() and (h["SIM_SPEC_CONFIRMED"] == 0).all()
        assert (h["REDSHIFT_FINAL_SOURCE"] == "specz").all()
    else:  # past the table's end the spectrum chance is its last value (1 here)
        assert (h["SIM_SPEC_CONFIRMED"] == 1).all() and (h["HOSTGAL_SPECZ"] < 0).all()
        assert (h["REDSHIFT_FINAL_SOURCE"] == "specz_confirmed").all()
    assert np.allclose(h["REDSHIFT_FINAL"], z_true, atol=1e-6)
    assert (h["REDSHIFT_FINAL_ERR"] == 1e-4).all()


needs_tables = pytest.mark.skipif(
    not all((elynx.DATA_DIR / "plasticc_searcheff" / f).exists() for f in sz.EFF_FILES.values()),
    reason="PLAsTiCC efficiency files not downloaded",
)


@needs_tables
@pytest.mark.slow
def test_add_specz_matches_a_new_run(tmp_path):
    """add-specz on a finished dataset gives what a run with model elasticc gives."""
    cmd = [sys.executable, "-m", "elynx.cli"]
    gen = ["generate", "--class", "SNIa-SALT3", "--n", "30", "--seed", "3", "--jobs", "1"]
    gen += ["--format", "parquet"]
    run_file = tmp_path / "elasticc.yaml"
    run_file.write_text("hosts: {safe_columns: true, specz: {model: elasticc}}\n")
    plain = tmp_path / "plain.yaml"
    plain.write_text("hosts: {safe_columns: true}\n")
    a, b = tmp_path / "a", tmp_path / "b"
    for rf, ds in ((plain, a), (run_file, b)):
        subprocess.run(cmd + gen + ["-c", str(rf), "-o", str(ds)], check=True, capture_output=True)
    phot = {p.name: p.read_bytes() for p in a.rglob("*_PHOT.parquet")}
    out = subprocess.run(
        cmd + ["add-specz", "-d", str(a)], check=True, capture_output=True, text=True
    )
    assert "classified from a spectrum" in out.stdout

    def heads(ds):
        h = pd.concat(pd.read_parquet(p) for p in sorted(ds.rglob("*_HEAD.parquet")))
        return h.set_index("SNID").sort_index()

    ha, hb = heads(a), heads(b)
    assert {p.name: p.read_bytes() for p in a.rglob("*_PHOT.parquet")} == phot  # unchanged
    cols = list(sz.ADD_SPECZ_COLUMNS) + list(sz.REDSHIFT_COLUMNS)
    pd.testing.assert_frame_equal(ha[cols], hb[cols], check_dtype=False)
    meta = json.loads((a / "A_DATASET.json").read_text())
    assert meta["specz"][-1]["model"] == "elasticc" and meta["specz"][-1]["n"] == len(ha)
    # running it again gives the same values
    subprocess.run(cmd + ["add-specz", "-d", str(a)], check=True, capture_output=True)
    pd.testing.assert_frame_equal(heads(a)[cols], ha[cols])
