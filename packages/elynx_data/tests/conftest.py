"""Small made-up datasets in the elynx folder layout (HEAD Parquet files only)."""

import json

import numpy as np
import pandas as pd
import pytest

# model: (class ID, number of objects, number of templates or None)
MODELS = {
    "SNIa-SALT3": (2222, 300, None),
    "SNIa-91bg": (2226, 60, 24),
    "SNII+HostXT_V19": (2224, 400, 24),
    "SNII-NMF": (2224, 200, 147),
    "SNIIP-Nugent": (2224, 120, 1),
    "SNIb-Templates": (2223, 90, 7),
    "TDE": (2243, 50, 40),
}


def _phot(rng, snids, model_k: int, new_style: bool) -> pd.DataFrame:
    """LSST g/r every 3 days and ZTF r every 2 days for 300 days; peak at day 100; longer-lived for later models."""
    rows = []
    for s in snids:
        t0 = 60000.0 + rng.uniform(0, 50)
        for survey, band, step in (("LSST", "g", 3.0), ("LSST", "r", 3.0), ("ZTF", "r", 2.0)):
            t = t0 + np.arange(0, 300, step) + rng.uniform(0, 1)
            width = 10.0 + 5.0 * model_k
            true = 1000.0 * np.exp(-0.5 * ((t - t0 - 100) / width) ** 2)
            err = np.full(len(t), 20.0 if survey == "LSST" else 60.0)
            flux = true + rng.normal(0, err)
            flag = np.where(flux / err >= 5, 4096, 0)
            d = {"MJD": t, "BAND": band, "SURVEY": survey, "PHOTFLAG": flag.astype(np.int32), "FLUXCAL": flux,
                 "FLUXCALERR": err, "SIM_FLUXCAL_TRUE": true, "SIM_MAGOBS": 27.5, "PSF_SIG1": 1.5, "SKY_SIG": 30.0,
                 "ZEROPT": 31.0, "MJD_NATIVE": t, "SNID": s}
            if new_style:
                d["EXPTIME"] = 30.0
            rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def write_dataset(root, name, new_style: bool, seed: int, snid_start: int = 1, models=None):
    """A dataset folder; ``new_style`` as made by elynx >= 0.2 (A_DATASET.json, SIM_TEMPLATE_KEY, SIM_HOST_OBJID)."""
    rng = np.random.default_rng(seed)
    ddir = root / name
    ddir.mkdir()
    if new_style:
        (ddir / "A_DATASET.json").write_text(json.dumps({"genversion": name}))
    snid = snid_start
    for model, (cid, n, n_t) in (models or MODELS).items():
        pdir = ddir / f"{name}_{model}" / "parquet"
        pdir.mkdir(parents=True)
        head = {"SNID": np.arange(snid, snid + n).astype(str), "SIM_CLASSID": np.full(n, cid),
                "SIM_REDSHIFT_CMB": rng.uniform(0.01, 1.0, n), "NOBS": rng.integers(5, 500, n),
                "NDET_LSST": rng.integers(0, 20, n), "NDET_ZTF": rng.integers(0, 3, n)}
        if n_t is not None:
            tmpl = rng.integers(0, n_t, n)
            head["SIM_selected_template"] = tmpl
            if new_style:
                head["SIM_TEMPLATE_KEY"] = [f"{model}:{x}" for x in tmpl]
        head["SIM_HOST_OBJID" if new_style else "HOSTGAL_OBJID"] = rng.integers(1, 400, n)
        df = pd.DataFrame(head)
        half = n // 2  # two chunk files
        df["MJD_TRIGGER"] = 0.0  # filled below from the first detections
        k = list(models or MODELS).index(model)
        for part, sl in (("0001", slice(None, half)), ("0002", slice(half, None))):
            sub = df.iloc[sl].copy()
            ph = _phot(rng, sub["SNID"], k, new_style)
            first = ph[ph["PHOTFLAG"] > 0].groupby("SNID")["MJD"].min()
            sub["MJD_TRIGGER"] = sub["SNID"].map(first).fillna(-9.0).to_numpy()
            sub["HOSTGAL_MAG_r"] = np.where(rng.uniform(size=len(sub)) < 0.1, -999.0, rng.uniform(18, 25, len(sub)))
            sub["HOSTGAL_PHOTOZ"] = sub["SIM_REDSHIFT_CMB"] + rng.normal(0, 0.05, len(sub))
            sub["HOSTGAL_PHOTOZ_ERR"] = 0.05
            sub["HOSTGAL_SPECZ"] = -9.0
            sub.to_parquet(pdir / f"{name}_{model}-{part}_HEAD.parquet", index=False)
            ph.to_parquet(pdir / f"{name}_{model}-{part}_PHOT.parquet", index=False)
        snid += n
    return ddir


@pytest.fixture
def datasets(tmp_path):
    """Two datasets whose SNIDs overlap, like TRAIN_02 and TRAIN_03."""
    old = write_dataset(tmp_path, "OLD_DS", new_style=False, seed=1)
    new = write_dataset(tmp_path, "NEW_DS", new_style=True, seed=2, snid_start=500)
    return old, new


def _export(root, file_format):
    from elynx_data import Catalog, Prepare, Split, export

    old = write_dataset(root, "OLD_DS", new_style=False, seed=1)
    new = write_dataset(root, "NEW_DS", new_style=True, seed=2, snid_start=500)
    cat = Catalog.open([old, new])
    split = Split.make(cat, "random", seed=0)
    prep = Prepare(points=["flux", "flux_err", "band", "detected", "exptime"], objects=["photoz"],
                   targets=["class", "redshift"], band_features=["curve", "curve_summary", "depth", "space"],
                   curve_grid=(1000, 300000, 32))
    export(cat, split, prep, root / "ex", shard_points=60_000, file_format=file_format, log=lambda *a: None)
    return root / "ex"


@pytest.fixture(scope="session")
def ex(tmp_path_factory):
    """An export with several shards per split, band features, an object feature (photo-z), class and redshift."""
    return _export(tmp_path_factory.mktemp("ex"), "safetensors")


@pytest.fixture(scope="session")
def ex_parquet(tmp_path_factory):
    """The same export, written as Parquet."""
    return _export(tmp_path_factory.mktemp("exp"), "parquet")
