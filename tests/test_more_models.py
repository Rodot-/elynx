"""Model-variant classes from issue #32: s11 templates and SNEMO."""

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
