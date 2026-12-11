"""HATS export of a dataset for LSDB (issue #39)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lsdb")
pytest.importorskip("hats_import")

from elynx.hats_export import export_hats, stage_tables  # noqa: E402


def _write_class(
    root: Path, cls: str, snids: list[str], extra: str, rng: np.random.Generator
) -> None:
    d = root / f"{root.name}_{cls}" / "parquet"
    d.mkdir(parents=True)
    n = len(snids)
    head = pd.DataFrame(
        {
            "SNID": snids,
            "RA": rng.uniform(0, 360, n),
            "DEC": rng.uniform(-60, 20, n),
            "SIM_REDSHIFT_CMB": rng.uniform(0.01, 1, n),
            extra: rng.normal(size=n),
        }
    )
    head.to_parquet(d / f"{root.name}_{cls}-0001_HEAD.parquet", index=False)
    rows = []
    for s in snids:
        for survey in ("LSST", "ZTF"):
            for k in range(3):
                rows.append((s, 60000.0 + k, "g", survey, float(rng.normal(100, 5))))
    phot = pd.DataFrame(rows, columns=["SNID", "MJD", "BAND", "SURVEY", "FLUXCAL"])
    phot.to_parquet(d / f"{root.name}_{cls}-0001_PHOT.parquet", index=False)


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ELYNX_T"
    rng = np.random.default_rng(1)
    _write_class(root, "SNIa", [str(i) for i in range(1, 41)], "SIM_x1", rng)
    _write_class(root, "KN_K17", [str(i) for i in range(41, 61)], "SIM_Mejecta", rng)
    return root


def test_stage_tables_shared_layout(dataset: Path, tmp_path: Path) -> None:
    files = stage_tables(dataset, tmp_path / "stage", surveys=["LSST"])
    objs = pd.concat(pd.read_parquet(f) for f in files["objects"])
    assert len(objs) == 60
    assert {"SIM_x1", "SIM_Mejecta", "CLASS"} <= set(objs.columns)
    assert objs.loc[objs.CLASS == "KN_K17", "SIM_x1"].isna().all()
    src = pd.concat(pd.read_parquet(f) for f in files["sources"])
    assert len(src) == 60 * 3 and set(src.SURVEY) == {"LSST"}
    assert src.RA.notna().all() and src.CLASS.notna().all()


def test_export_and_read_with_lsdb(dataset: Path, tmp_path: Path) -> None:
    import lsdb

    out = tmp_path / "hats"
    paths = export_hats(dataset, out, jobs=1, memory_per_job="1GB", pictures=False)
    assert not (out / "_staging").exists()
    objects = lsdb.open_catalog(paths["objects"])
    sources = lsdb.open_catalog(paths["sources"])
    # every column is loaded by default, so the light curves carry their fluxes
    assert {"FLUXCAL", "MJD", "BAND", "SURVEY"} <= set(sources.columns)
    assert {"SIM_x1", "SIM_Mejecta", "CLASS"} <= set(objects.columns)
    lc = objects.join_nested(
        sources, left_on="SNID", right_on="SNID", nested_column_name="lc"
    ).compute()
    assert len(lc) == 60
    one = lc[lc.SNID == "7"].iloc[0]
    assert one.CLASS == "SNIa" and len(one.lc) == 6
    head = pd.read_parquet(next(dataset.rglob("*SNIa-0001_HEAD.parquet")))
    assert np.isclose(one.RA, head.loc[head.SNID == "7", "RA"].iloc[0])
    with pytest.raises(FileExistsError):
        export_hats(dataset, out, jobs=1, memory_per_job="1GB", pictures=False)


def test_unknown_class(dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NOPE"):
        stage_tables(dataset, tmp_path / "s", classes=["NOPE"])
