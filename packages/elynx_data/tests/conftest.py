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
        df.iloc[:half].to_parquet(pdir / f"{name}_{model}-0001_HEAD.parquet", index=False)
        df.iloc[half:].to_parquet(pdir / f"{name}_{model}-0002_HEAD.parquet", index=False)
        snid += n
    return ddir


@pytest.fixture
def datasets(tmp_path):
    """Two datasets whose SNIDs overlap, like TRAIN_02 and TRAIN_03."""
    old = write_dataset(tmp_path, "OLD_DS", new_style=False, seed=1)
    new = write_dataset(tmp_path, "NEW_DS", new_style=True, seed=2, snid_start=500)
    return old, new
