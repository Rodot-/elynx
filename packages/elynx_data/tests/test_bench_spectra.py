"""T13 (4MOST spectra benchmark, issue #138): the parts that don't need a GPU or real data."""

import numpy as np
import pandas as pd
import pytest
from conftest import write_dataset

from elynx_data.benchmarks.spectra import (
    VARIANTS,
    build_spectrum_network,
    read_spectra,
    redshift_rows,
    spectrum_inputs,
)


def test_spectrum_inputs():
    rng = np.random.default_rng(0)
    flux = 1e-17 * (1 + rng.normal(0, 0.1, (4, 287)))
    err = np.full_like(flux, 1e-18)
    x = spectrum_inputs(flux, err)
    assert x.shape == (4, 3, 95) and x.dtype == np.float32
    assert np.allclose(np.median(np.abs(x[:, 0]), axis=1) * 1.4826, 1.0, atol=0.05)  # own size
    snr = flux[:, :3].sum(1) / np.sqrt(3 * 1e-36)
    assert np.allclose(x[:, 1, 0], np.arcsinh(snr) / 3, rtol=1e-4)
    assert np.allclose(x[:, 2], x[:, 2, :1]) and abs(x[0, 2, 0]) < 0.5  # log size, ~1e-17 -> ~0
    # brighter by 10x: same shape, size row up by 1/1.5
    y = spectrum_inputs(10 * flux, err)
    assert np.allclose(y[:, 0], x[:, 0], atol=1e-5)
    assert np.allclose(y[:, 2] - x[:, 2], 1 / 1.5, atol=1e-5)
    # bad bins do not give NaN
    flux[0, 5] = np.nan
    err[1, 7] = 0.0
    assert np.isfinite(spectrum_inputs(flux, err)).all()


def test_read_spectra(tmp_path):
    ddir = write_dataset(tmp_path, "DS", new_style=True, seed=0)
    assert read_spectra(ddir).empty
    mdir = next(ddir.glob("DS_*/parquet"))
    pd.DataFrame({"SNID": ["1", "2"], "MJD": [1.0, 2.0], "EXPTIME": 2700.0,
                  "FLUX": [np.ones(287), np.ones(287)], "FLUXERR": [np.ones(287)] * 2,
                  }).to_parquet(mdir / "DS_X-0001_SPEC.parquet")  # fmt: skip
    sp = read_spectra(ddir)
    assert list(sp["SNID"]) == ["1", "2"] and set(sp["DATASET"]) == {"DS"}
    assert sp["MODEL"].iloc[0] == mdir.parent.name[3:]


@pytest.mark.parametrize("variant", VARIANTS)
def test_network_shapes(variant):
    torch = pytest.importorskip("torch")
    use_lc, use_spec = variant != "spec", variant != "lc"
    net = build_spectrum_network("gru", 6, 95 if use_spec else 0, use_lc, 5)
    x, mask = torch.zeros(3, 10, 6), torch.ones(3, 10, dtype=torch.bool)
    spec = torch.zeros(3, 3, 95) if use_spec else None
    assert net(x, mask, spec).shape == (3, 5)


def test_redshift_rows():
    v = pd.DataFrame({
        "SPEC_SNR15": [-9.0, 2.0, 6.0, 12.0],
        "SPEC_Z": [-9.0, -9.0, 0.101, 0.5],
        "HOSTGAL_PHOTOZ": [0.1, 0.3, 0.12, -9.0],
        "SIM_REDSHIFT_CMB": [0.1, 0.2, 0.1, 0.5],
    })  # fmt: skip
    rows = {r["source"]: r for r in redshift_rows(v)}
    assert rows["photo-z"]["objects"] == 2  # no spectrum: not a test object; -9: no photo-z
    assert rows["spectrum"]["objects"] == 2  # S/N >= 5 only
    assert rows["spectrum"]["median_dz"] == pytest.approx(
        0.001 / 1.1 / 2, rel=1e-6
    )  # median of 0.001/1.1 and 0
    assert rows["photo-z"]["outliers_0.15"] == 0.0
