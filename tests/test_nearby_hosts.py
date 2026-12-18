"""Host library parts (issue #67): COSMOS2020 above z = 4.6, and nearby NSA galaxies."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.cosmology import FlatLambdaCDM

import elynx.hosts as hosts_mod
from elynx import ghost, hostsed, nsa
from elynx.hosts import HOST_MAG_COLS, HostLibrary, read_library

COSMO = FlatLambdaCDM(H0=70, Om0=0.315)


def _lib(ids, z, r, start_ra=150.0):
    """A small library table with the columns the host code reads."""
    n = len(ids)
    df = pd.DataFrame(
        {
            "id": np.asarray(ids, np.int64),
            "ra": np.full(n, start_ra),
            "dec": np.full(n, 2.0),
            "flux_radius": np.full(n, 5.0),
            "lp_zpdf": np.asarray(z, float),
            "lp_zpdf_l68": np.asarray(z, float),
            "lp_zpdf_u68": np.asarray(z, float),
            "lp_mass_med": np.full(n, 10.0),
            "lp_sfr_med": np.full(n, 0.0),
            "lp_type": 0,
        }
    )
    for col in HOST_MAG_COLS.values():
        df[col] = np.asarray(r, float)
    return df


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    (tmp_path / "hosts").mkdir()
    monkeypatch.setattr(hosts_mod, "DATA_DIR", tmp_path)
    return tmp_path


def test_highz_rows_come_after_and_leave_the_rest_alone(data_dir):
    # ties in redshift: the main part must sort exactly as on its own
    main = _lib(np.arange(1, 9), [0.5, 0.2, 0.5, 0.2, 1.0, 0.5, 4.5, 0.2], np.full(8, 22.0))
    main.to_parquet(data_dir / "hosts/cosmos2020_hostlib.parquet")
    alone = read_library({})
    _lib([100, 101], [6.0, 4.7], [26.0, 26.0]).to_parquet(
        data_dir / "hosts/cosmos2020_hostlib_highz.parquet"
    )
    both = read_library({})
    assert both["id"].tolist()[: len(alone)] == alone["id"].tolist()
    assert both["id"].tolist()[len(alone) :] == [101, 100]
    assert np.all(np.diff(both["lp_zpdf"].to_numpy()) >= 0)
    assert len(read_library({"highz_library": None})) == len(alone)


def _write_nsa(path, df, area=8000.0, cosmos_area=1.5, zmax_use=0.12):
    meta = {
        "area_deg2": area,
        "cosmos_area_deg2": cosmos_area,
        "r_limit": nsa.R_LIMIT,
        "zmax_use": zmax_use,
    }
    t = pa.Table.from_pandas(df, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), nsa.META_KEY: json.dumps(meta)})
    pq.write_table(t, path)


def test_nearby_counts_each_galaxy_once(data_dir):
    # COSMOS2020: one bright (r = 14) and one faint (r = 20) galaxy at z = 0.05;
    # NSA: one bright (r = 15) and, for the test, one fainter than its limit (r = 18.5)
    _lib([1, 2], [0.05, 0.05], [14.0, 20.0]).to_parquet(
        data_dir / "hosts/cosmos2020_hostlib.parquet"
    )
    near = _lib([nsa.ID_OFFSET + 1, nsa.ID_OFFSET + 2], [0.05, 0.05], [15.0, 18.5], 30.0)
    _write_nsa(data_dir / "hosts/nsa_hostlib.parquet", near)
    with pytest.raises(ValueError, match="nearby"):
        read_library({"nearby": "sdss"})
    lib = HostLibrary({"nearby": "nsa"}, COSMO)
    assert sorted(lib.df["source"].tolist()) == [0, 0, 1, 1]
    cand = np.arange(len(lib.df))
    f = lib.nearby_factor(0.05, cand)
    by_id = dict(zip(lib.df["id"].to_numpy(), f, strict=True))
    assert by_id[1] == 0.0  # bright COSMOS galaxy: counted from the NSA instead
    assert by_id[2] == pytest.approx(1 / 1.5)  # faint COSMOS galaxy, per COSMOS area
    assert by_id[nsa.ID_OFFSET + 1] == pytest.approx(1 / 8000.0)
    assert by_id[nsa.ID_OFFSET + 2] == 0.0  # too faint for the NSA
    # above zmax_use only COSMOS2020 galaxies count
    f = lib.nearby_factor(0.2, cand)
    assert np.all(f[lib.df["source"].to_numpy() == 1] == 0)
    assert np.all(f[lib.df["source"].to_numpy() == 0] == 1)
    # without the option nothing changes
    assert HostLibrary({}, COSMO).nearby_factor(0.05, np.arange(2)) is None


def test_nearby_draw_uses_nsa_hosts(data_dir):
    rng = np.random.default_rng(0)
    n = 200
    _lib(np.arange(1, n + 1), rng.uniform(0.04, 0.06, n), np.full(n, 20.5)).to_parquet(
        data_dir / "hosts/cosmos2020_hostlib.parquet"
    )
    near = _lib(nsa.ID_OFFSET + np.arange(n), rng.uniform(0.04, 0.06, n), np.full(n, 15.0), 30.0)
    near["lp_mass_med"] = 11.0
    _write_nsa(data_dir / "hosts/nsa_hostlib.parquet", near, area=1.5)  # equal areas
    lib = HostLibrary({"nearby": "nsa"}, COSMO)
    z = np.full(300, 0.05)
    d = lib.draw(z, np.full(300, 10.0), np.full(300, 0.0), np.random.default_rng(1))
    from_nsa = d["HOSTGAL_OBJID"].to_numpy() >= nsa.ID_OFFSET
    # mass weighting, equal areas and counts: NSA hosts (10x the mass) win ~10 to 1
    assert 0.8 < from_nsa.mean() < 0.97
    assert np.all(d.loc[from_nsa, "HOSTGAL_LOGMASS"] == 11.0)


def test_fit_fluxes_recovers_a_spectrum():
    filters = hostsed.svo_filters(nsa.SDSS_SVO, "SDSS")
    z = np.array([0.03, 0.08])
    coef_true = np.zeros((2, hostsed.N_TEMPLATES))
    coef_true[0, 0], coef_true[1, 9] = 1.0, 2.0
    mats = [hostsed.band_matrix(float(zz), filters) for zz in z]
    flux = np.stack([m @ c for m, c in zip(mats, coef_true, strict=True)])
    err = 0.01 * flux
    coef, chi2, nb, _, _ = ghost.fit_fluxes(flux, err, z, filters, zstep=0.001)
    model = np.stack([m @ c for m, c in zip(mats, coef, strict=True)])
    assert np.allclose(model, flux, rtol=0.02)
    assert np.all(nb == 5)


def test_nsa_ids_cannot_clash_with_cosmos():
    assert nsa.ID_OFFSET > 2_000_000
