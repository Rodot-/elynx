"""Model-variant classes from issue #32: s11 templates and SNEMO; Pierel 2018 templates (#124)."""

import numpy as np
import pytest

from elynx import DATA_DIR
from elynx.config import load_class_config
from elynx.models.factory import build_model, load_snemo_coeffs

SNEMO_TABLE = DATA_DIR / "snemo" / "AllCoeffs_machinereadabletable.txt"


@pytest.mark.skipif(not SNEMO_TABLE.exists(), reason="run scripts/fetch_snemo_coeffs.py")
def test_snemo_table():
    c7, c2 = load_snemo_coeffs(7), load_snemo_coeffs(2)
    assert c7.shape == (171, 6) and c2.shape == (171, 1)
    assert np.isfinite(c7).all()


@pytest.mark.skipif(not SNEMO_TABLE.exists(), reason="run scripts/fetch_snemo_coeffs.py")
def test_snemo_sample_brightness():
    spec = build_model(load_class_config("SNIa-SNEMO"))
    rng = np.random.default_rng(1)
    p = spec.sample(500, np.full(500, 0.1), rng, np.full(500, 38.3))
    assert np.allclose(np.mean(p["MB_abs"]), -19.365, atol=0.02)
    assert set(p) >= {"c0", "c1", "c6", "snemo_index", "host_ebv"}
    # each object carries one published supernova's coefficients
    tab = load_snemo_coeffs(7)
    assert np.allclose(p["c3"], tab[p["snemo_index"], 2])


@pytest.mark.parametrize("cls", ["SNII-s11", "SNIbc-s11"])
def test_s11_classes_build(cls):
    spec = build_model(load_class_config(cls))
    assert len(spec.meta["sncosmo_sources"]) == 4


@pytest.mark.parametrize("cls,n", [("SNII-P18", 24), ("SNIbc-P18", 15)])
def test_p18_classes_build(cls, n):
    """Pierel et al. 2018 templates (sncosmo version 2.0), to 2.5 micron (issue #124)."""
    spec = build_model(load_class_config(cls))
    assert len(spec.meta["sncosmo_sources"]) == n
    assert all(s.endswith("@2.0") for s in spec.meta["sncosmo_sources"])
    lo, hi = spec.wave_range({"selected_template": 0})
    assert lo < 3000 and hi >= 24900


def test_retired_classes_only_by_name():
    from elynx.pipeline import resolve_classes

    for spec in ("transients", "all"):
        names = resolve_classes(spec)
        assert "SNII-P18" in names and "SNIbc-P18" in names
        assert "SNII-s11" not in names and "SNIbc-s11" not in names
    assert resolve_classes(["SNII-s11"]) == ["SNII-s11"]
    assert load_class_config("SNII-s11")["retired"] is True


@pytest.mark.skipif(not SNEMO_TABLE.exists(), reason="run scripts/fetch_snemo_coeffs.py")
def test_snemo_nir_join():
    import sncosmo

    from elynx.models.snemo_nir import SNEMONIRSource

    s, o = SNEMONIRSource(), sncosmo.get_source("snemo7")
    p = dict(c0=1.0, As=0.0, **{f"c{i + 1}": v for i, v in enumerate(load_snemo_coeffs(7)[5])})
    s.set(**p)
    o.set(**p)
    ph = np.array([0.0, 10.0, 30.0])
    w = np.linspace(3400.0, 8500.0, 40)
    assert np.array_equal(s.flux(ph, w), o.flux(ph, w))  # SNEMO unchanged inside
    assert (s.minwave(), s.maxwave()) == (2000.0, 20000.0)
    # the red edge meets within 10% near maximum
    a, b = s.flux(ph, np.array([8580.0])), s.flux(ph, np.array([8592.0]))
    assert np.allclose(b / a, 1.0, atol=0.1)


@pytest.mark.skipif(not SNEMO_TABLE.exists(), reason="run scripts/fetch_snemo_coeffs.py")
def test_snemo_optical_only_option():
    cfg = load_class_config("SNIa-SNEMO")
    cfg["model"]["extend"] = "none"
    assert build_model(cfg).wave_range({}) == (3305.0, 8586.0)
    assert build_model(load_class_config("SNIa-SNEMO")).wave_range({}) == (2000.0, 20000.0)
