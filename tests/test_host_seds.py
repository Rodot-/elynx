"""Host spectra (issue #78): templates, the fit, per-object weights and the spectra files.

The real EAZY templates are not needed: a fake template set (13 smooth spectra, tabulated at
14 redshifts like the real ones) is written to a temporary folder.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from scipy.optimize import nnls

from elynx import hostsed

ZGRID = np.linspace(0.0, 12.0, 14)


@pytest.fixture
def fake_templates(tmp_path, monkeypatch):
    """13 smooth templates whose shape changes a little with the grid redshift."""
    wave = np.geomspace(91.0, 1e6, 3000)
    for k, name in enumerate(hostsed.TEMPLATE_FILES):
        flux = np.empty((len(wave), len(ZGRID)))
        for j, z in enumerate(ZGRID):
            centre = 1000.0 * 1.4**k
            flux[:, j] = (1 + 0.05 * z) * np.exp(-0.5 * (np.log(wave / centre) / 0.6) ** 2)
        cols = fits.ColDefs(
            [
                fits.Column(name="wave", format="D", array=wave),
                fits.Column(name="flux", format=f"{len(ZGRID)}D", array=flux),
            ]
        )
        hdu = fits.BinTableHDU.from_columns(cols)
        for j, z in enumerate(ZGRID):
            hdu.header[f"Z{j}"] = z
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / name)
    hostsed.load_templates.cache_clear()
    monkeypatch.setattr(hostsed, "download_templates", lambda folder=None: tmp_path)
    yield tmp_path
    hostsed.load_templates.cache_clear()


def _box(lo, hi):
    w = np.linspace(lo - 50, hi + 50, 400)
    return w, ((w > lo) & (w < hi)).astype(float)


def test_templates_are_linear_in_redshift_between_grid_points(fake_templates):
    w, f0 = hostsed.template_fnu(ZGRID[1])
    _, f1 = hostsed.template_fnu(ZGRID[2])
    _, fm = hostsed.template_fnu(0.5 * (ZGRID[1] + ZGRID[2]))
    assert np.allclose(fm, 0.5 * (f0 + f1))
    assert f0.shape == (hostsed.N_TEMPLATES, len(w))


def test_host_sed_is_linear_in_the_weights_and_frames_agree(fake_templates):
    a, b = np.zeros(13), np.zeros(13)
    a[2], b[7] = 1.0, 3.0
    z = 0.4
    wave = np.geomspace(2000, 20000, 50)
    sa, sb = hostsed.host_sed(a, z, wave), hostsed.host_sed(b, z, wave)
    assert np.allclose(hostsed.host_sed(a + b, z, wave), sa + sb)
    rest = hostsed.host_sed(a, z, wave / (1 + z), frame="rest")
    assert np.allclose(rest, sa)
    assert np.isnan(hostsed.host_sed(np.full(13, np.nan), z, wave)).all()
    with pytest.raises(ValueError):
        hostsed.host_sed(np.ones(12), z, wave)


def test_igm_absorbs_only_blueward_of_lyman_alpha():
    z = 3.0
    w = np.array([3000.0, 4500.0, 4900.0, 6000.0])
    t = hostsed.igm_transmission(w, z)
    assert t[2] == 1.0 and t[3] == 1.0
    assert 0.0 <= t[0] < t[1] < 1.0
    assert np.all(hostsed.igm_transmission(w, 0.0) == 1.0)


def test_fit_recovers_known_weights(fake_templates):
    filters = {f"b{i}": _box(lo, lo * 1.25) for i, lo in enumerate(np.geomspace(1500, 40000, 30))}
    z = 0.8
    amat = hostsed.band_matrix(z, filters)
    truth = np.zeros(13)
    truth[[1, 5, 9]] = [2.0, 0.5, 1.0]
    flux = amat @ truth
    s = np.abs(amat).max(axis=0)
    c, _ = nnls(amat / s, flux)
    assert np.allclose(c / s, truth, rtol=1e-4, atol=1e-6 * truth.max())


def test_object_columns_scale_the_library_galaxy_to_the_object(fake_templates):
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    fit = pd.DataFrame(
        {"z": [0.5, 1.0], **{f"c{k:02d}": [1.0, 2.0] for k in range(13)}}, index=[11, 22]
    )
    fit.index.name = "id"
    head = pd.DataFrame(
        {
            "SNID": ["1", "2", "3", "4"],
            "HOSTGAL_OBJID": [11, 22, -999, 33],  # 33: no fit
            "SIM_REDSHIFT_CMB": [0.5, 2.0, 0.3, 0.3],
        }
    )
    cols = hostsed.object_columns(head, cosmo, fit)
    assert list(cols.columns) == [*hostsed.WEIGHT_COLUMNS, hostsed.ZTEMPLATE_COLUMN]
    # same redshift: weights unchanged
    assert np.allclose(cols.iloc[0, :13], 1.0)
    assert cols[hostsed.ZTEMPLATE_COLUMN].iloc[1] == 1.0
    dl1, dl2 = cosmo.luminosity_distance([1.0, 2.0]).value
    assert np.allclose(cols.iloc[1, :13], 2.0 * (dl1 / dl2) ** 2 * 3.0 / 2.0)
    assert (cols.iloc[2:] == -999.0).all().all()

    # safe columns and the true host of objects reported as hostless
    safe = head.rename(columns={"HOSTGAL_OBJID": "SIM_HOST_OBJID"})
    safe["SIM_HOST_TRUE_OBJID"] = [11, 22, 11, -999]
    cols2 = hostsed.object_columns(safe, cosmo, fit)
    assert cols2[hostsed.ZTEMPLATE_COLUMN].iloc[2] == 0.5


def test_spectra_file_round_trip(fake_templates, tmp_path):
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    fit = pd.DataFrame({"z": [0.5], **{f"c{k:02d}": [1.0] for k in range(13)}}, index=[11])
    head = pd.DataFrame(
        {"SNID": ["7", "8"], "HOSTGAL_OBJID": [11, -999], "SIM_REDSHIFT_CMB": [0.6, 0.6]}
    )
    head = pd.concat([head, hostsed.object_columns(head, cosmo, fit)], axis=1)
    path = tmp_path / "x_HOSTSED.parquet"
    hostsed.write_spectra(head, path)
    wave, snid, fnu = hostsed.read_spectra(path)
    assert np.allclose(wave, hostsed.SPECTRUM_WAVE)
    assert list(snid) == ["7", "8"]
    assert fnu.dtype == np.float32 and fnu.shape == (2, len(wave))
    expect = hostsed.host_sed(
        head[list(hostsed.WEIGHT_COLUMNS)].iloc[0].to_numpy(), 0.6, wave, z_template=0.5
    )
    assert np.allclose(fnu[0], expect, rtol=1e-5)
    assert np.isnan(fnu[1]).all()


def test_fit_info(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"id": [1], "z": [0.1]})
    pq.write_table(table, tmp_path / "plain.parquet")
    assert hostsed.fit_info(str(tmp_path / "plain.parquet")) == {}
    meta = {"zero_point_passes": 5, "zero_point_corrections_mag": {"hsc_g": 0.01}}
    table = table.replace_schema_metadata({b"elynx_hostsed": json.dumps(meta).encode()})
    pq.write_table(table, tmp_path / "meta.parquet")
    assert hostsed.fit_info(str(tmp_path / "meta.parquet")) == meta


def test_zero_points_keep_band_to_band_part():
    """The smooth part of the corrections is taken out; the HSC bands average zero."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "fit_host_seds.py"
    spec = importlib.util.spec_from_file_location("fit_host_seds", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(1)
    bands = [f"b{k}" for k in range(12)] + ["hsc_g", "hsc_r", "hsc_i"]
    logpiv = np.linspace(3.2, 4.6, len(bands))
    jitter = rng.normal(0, 0.05, len(bands))
    jitter -= np.polyval(np.polyfit(logpiv, jitter, 3), logpiv)
    smooth = 0.3 - 0.2 * logpiv + 0.05 * logpiv**3
    dm = -2.5 * np.log10(mod.zero_points(10 ** (-0.4 * (jitter + smooth)), logpiv, bands))
    expect = jitter - jitter[-3:].mean()
    assert np.allclose(dm, expect, atol=1e-9)
    assert abs(dm[-3:].mean()) < 1e-12
