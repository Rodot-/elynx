"""Tests for ``elynx subset``: a smaller dataset with the same objects and unchanged values."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from elynx.subset import choose_snids, subset_dataset

GEN = "ELYNX_T"
SIZES = {"SNIa": 30, "KN_K17": 4}  # KN_K17 has fewer objects than per_class
BANDS = ["g", "r"]


def _write_class(
    root: Path, model: str, n: int, snid0: int, rng: np.random.Generator
) -> list[int]:
    d = root / f"{GEN}_{model}"
    (d / "parquet").mkdir(parents=True)
    snids = list(range(snid0, snid0 + n))
    nobs = rng.integers(1, 6, n)
    start = np.concatenate([[1], np.cumsum(nobs + 1)[:-1] + 1])
    meta = {b"ELYNXVER": b"0.4.0", b"RUN_ID": b"1"}
    # two chunks, as real datasets have
    halves = [slice(0, n // 2), slice(n // 2, n)]
    for k, h in enumerate(halves, start=1):
        sn, no = snids[h], nobs[h]
        head = pa.table(
            {
                "SNID": pa.array(sn, pa.int64()),
                "NOBS": pa.array(no, pa.int32()),
                "PTROBS_MIN": pa.array(start[h], pa.int32()),
                "PTROBS_MAX": pa.array(start[h] + no - 1, pa.int32()),
                "SIM_REDSHIFT_CMB": pa.array(rng.random(len(sn)), pa.float32()),
            }
        ).replace_schema_metadata(meta)
        phot_sn = np.repeat(sn, no)
        phot = pa.table(
            {
                "SNID": pa.array(phot_sn, pa.int64()),
                "MJD": pa.array(rng.random(len(phot_sn)) * 100, pa.float64()),
                "FLUXCAL": pa.array(rng.normal(size=len(phot_sn)), pa.float32()),
            }
        ).replace_schema_metadata(meta)
        grid_sn = np.repeat(sn, 3)
        grid = pa.table(
            {"SNID": pa.array(grid_sn, pa.int64()), "TRUEFLUX": pa.array(rng.random(len(grid_sn)))}
        )
        stem = d / "parquet" / f"{GEN}_{model}-{k:04d}"
        pq.write_table(head, f"{stem}_HEAD.parquet")
        pq.write_table(phot, f"{stem}_PHOT.parquet")
        pq.write_table(grid, f"{stem}_TRUEGRID.parquet")
    lines = [f"# DUMP truth table for {GEN}_{model}\n", "VARNAMES: SNID Z\n"]
    lines += [f"SN: {s} {0.1 * i:.2f}\n" for i, s in enumerate(snids)]
    (d / f"{GEN}_{model}.DUMP").write_text("".join(lines))
    (d / f"{GEN}_{model}.README").write_text(f"# {GEN}_{model}\n# generated today\n{{}}\n")
    (d / f"{GEN}_{model}.LIST").write_text(f"{GEN}_{model}-0001_HEAD.FITS.gz\n")
    return snids


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    root = tmp_path / GEN
    root.mkdir()
    objects = []
    for i, (model, n) in enumerate(SIZES.items()):
        for s in _write_class(root, model, n, 1 + 1000 * i, rng):
            objects.append((model, s))
    (root / "A_DATASET.json").write_text(json.dumps({"genversion": GEN, "host_images": [{}]}))
    (root / "A_HISTORY.TXT").write_text("made\n")
    (root / "A_FORMAT.TXT").write_text("format\n")
    (root / "A_CARDS").mkdir()
    (root / "A_CARDS" / "MUA001.yaml").write_text("survey: MUA001\n")

    # host images: 10 hosts, one object without a host
    h = root / "HOSTIMG"
    h.mkdir()
    n_hosts = 10
    host_of = rng.integers(0, n_hosts, len(objects))
    host_of[0] = -1
    pd.DataFrame(
        {
            "CLASS": [m for m, _ in objects],
            "SNID": [s for _, s in objects],
            "HOST_INDEX": host_of,
            "SCALE": rng.random(len(objects)),
        }
    ).to_parquet(h / "objects.parquet", index=False)
    pd.DataFrame({"HOST_INDEX": np.arange(n_hosts), "ra": rng.random(n_hosts)}).to_parquet(
        h / "hosts.parquet", index=False
    )
    np.save(h / "stamps_hst.npy", rng.random((n_hosts, 4, 4)).astype(np.float16))
    np.save(h / "stamps_sersic.npy", rng.random((n_hosts, 4, 4)).astype(np.float16))
    np.save(h / "real_ztf.npy", rng.random((n_hosts, len(BANDS), 3, 3)).astype(np.float16))
    np.save(
        h / "real_ztf.mask.npy", rng.integers(0, 255, (n_hosts, len(BANDS), 2)).astype(np.uint8)
    )
    pd.DataFrame(
        {
            "HOST_INDEX": np.tile(np.arange(n_hosts), len(BANDS)),
            "BAND": np.repeat(BANDS, n_hosts),
            "HAS_IMAGE": True,
            "PEAK_NJY": rng.random(n_hosts * len(BANDS)),
        }
    ).to_parquet(h / "real_ztf.parquet", index=False)
    (h / "real_ztf.json").write_text(json.dumps({"bands": BANDS, "n_hosts": n_hosts}))
    (h / "HOSTIMG.json").write_text(json.dumps({"n_hosts": n_hosts, "n_objects": len(objects)}))
    # colour gradients (issue #30): per-host maps and table, per-object bulge spectra
    np.save(h / "bulge_share.npy", rng.random((n_hosts, 4, 4)).astype(np.float16))
    pd.DataFrame(
        {
            "HOST_INDEX": np.arange(n_hosts),
            "HAS_BULGE": np.arange(n_hosts) % 2 == 0,
            "BULGE_SUM_HST": rng.random(n_hosts),
        }
    ).to_parquet(h / "bulge.parquet", index=False)
    np.save(h / "bulge_sed.npy", rng.random((len(objects), 5)).astype(np.float32))
    (h / "BULGE.json").write_text(
        json.dumps({"n_hosts": n_hosts, "wave_angstrom": [1, 2, 3, 4, 5]})
    )
    return root


def _read(root: Path, gen: str, model: str, table: str) -> pd.DataFrame:
    files = sorted((root / f"{gen}_{model}" / "parquet").glob(f"*_{table}.parquet"))
    return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)


def test_choose_snids_is_repeatable_and_ordered() -> None:
    s = np.arange(100, 200)
    a = choose_snids(s, 10, 0, "SNIa")
    assert np.array_equal(a, choose_snids(s, 10, 0, "SNIa"))
    assert np.all(np.diff(a) > 0) and len(a) == 10
    assert not np.array_equal(a, choose_snids(s, 10, 0, "TDE"))
    assert np.array_equal(choose_snids(s[:5], 10, 0, "SNIa"), s[:5])


def test_subset_keeps_rows_unchanged(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "ELYNX_T_dev"
    info = subset_dataset(dataset, out, per_class=12, seed=1, log=lambda m: None)
    assert info["classes"]["SNIa"]["objects"] == 12
    assert info["classes"]["KN_K17"]["objects"] == 4  # fewer than per_class: all kept

    for model in SIZES:
        src_head = _read(dataset, GEN, model, "HEAD")
        head = _read(out, "ELYNX_T_dev", model, "HEAD")
        keep = set(head.SNID)
        ref = src_head[src_head.SNID.isin(keep)].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            head.drop(columns=["PTROBS_MIN", "PTROBS_MAX"]),
            ref.drop(columns=["PTROBS_MIN", "PTROBS_MAX"]),
        )
        for table in ("PHOT", "TRUEGRID"):
            src = _read(dataset, GEN, model, table)
            new = _read(out, "ELYNX_T_dev", model, table)
            pd.testing.assert_frame_equal(new, src[src.SNID.isin(keep)].reset_index(drop=True))
        # pointers match the new PHOT order (1-based, one-row gap as in FITS)
        phot = _read(out, "ELYNX_T_dev", model, "PHOT")
        pos = 1
        for _, n, lo, hi in zip(
            head.SNID, head.NOBS, head.PTROBS_MIN, head.PTROBS_MAX, strict=True
        ):
            assert (lo, hi) == (pos, pos + n - 1)
            pos += n + 1
        assert len(phot) == head.NOBS.sum()
        # one Parquet chunk, no FITS; DUMP keeps only the kept objects
        files = sorted(p.name for p in (out / f"ELYNX_T_dev_{model}").rglob("*") if p.is_file())
        assert not any(f.endswith(".FITS.gz") for f in files)
        dump = (out / f"ELYNX_T_dev_{model}" / f"ELYNX_T_dev_{model}.DUMP").read_text()
        assert sorted(
            int(x.split()[1]) for x in dump.splitlines() if x.startswith("SN:")
        ) == sorted(keep)
        meta = pq.read_schema(
            next((out / f"ELYNX_T_dev_{model}" / "parquet").glob("*_PHOT.parquet"))
        ).metadata
        assert meta[b"ELYNXVER"] == b"0.4.0" and json.loads(meta[b"SUBSET_OF"])["source"] == GEN

    ds = json.loads((out / "A_DATASET.json").read_text())
    assert ds["genversion"] == "ELYNX_T_dev" and ds["formats"] == ["parquet"]
    assert ds["subset_of"]["n_objects"] == {"KN_K17": 4, "SNIa": 12}
    assert "SUBSET of ELYNX_T" in (out / "A_HISTORY.TXT").read_text()
    assert (out / "A_CARDS" / "MUA001.yaml").exists()


def test_subset_host_images(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "ELYNX_T_dev"
    subset_dataset(dataset, out, per_class=12, seed=1, log=lambda m: None)
    src, new = dataset / "HOSTIMG", out / "HOSTIMG"
    so, no = pd.read_parquet(src / "objects.parquet"), pd.read_parquet(new / "objects.parquet")
    kept = {(m, s) for m in SIZES for s in _read(out, "ELYNX_T_dev", m, "HEAD").SNID}
    assert set(zip(no.CLASS, no.SNID, strict=True)) == kept
    s_stamps = np.load(src / "stamps_hst.npy")
    n_stamps = np.load(new / "stamps_hst.npy")
    s_real, n_real = np.load(src / "real_ztf.npy"), np.load(new / "real_ztf.npy")
    s_tab, n_tab = (
        pd.read_parquet(src / "real_ztf.parquet"),
        pd.read_parquet(new / "real_ztf.parquet"),
    )
    nh_src, nh_new = len(s_stamps), len(n_stamps)
    assert len(pd.read_parquet(new / "hosts.parquet")) == nh_new == len(n_real)
    assert len(n_tab) == nh_new * len(BANDS)
    sidx = so.set_index(["CLASS", "SNID"]).HOST_INDEX
    for _, row in no.iterrows():
        old = sidx[(row.CLASS, row.SNID)]
        if old < 0:
            assert row.HOST_INDEX == -1
            continue
        assert np.array_equal(n_stamps[row.HOST_INDEX], s_stamps[old])
        assert np.array_equal(n_real[row.HOST_INDEX], s_real[old])
        for b in range(len(BANDS)):  # band-major tables, as elynx_data reads them
            assert n_tab.PEAK_NJY[b * nh_new + row.HOST_INDEX] == s_tab.PEAK_NJY[b * nh_src + old]
            assert n_tab.HOST_INDEX[b * nh_new + row.HOST_INDEX] == row.HOST_INDEX
    meta = json.loads((new / "HOSTIMG.json").read_text())
    assert meta["n_hosts"] == nh_new and meta["n_objects"] == len(no)
    # bulge files follow the same renumbering (hosts) and rows (objects)
    s_sh, n_sh = np.load(src / "bulge_share.npy"), np.load(new / "bulge_share.npy")
    s_b, n_b = pd.read_parquet(src / "bulge.parquet"), pd.read_parquet(new / "bulge.parquet")
    s_sed, n_sed = np.load(src / "bulge_sed.npy"), np.load(new / "bulge_sed.npy")
    assert len(n_sh) == len(n_b) == nh_new and len(n_sed) == len(no)
    assert n_b.HOST_INDEX.tolist() == list(range(nh_new))
    srow = {k: i for i, k in enumerate(zip(so.CLASS, so.SNID, strict=True))}
    for i, row in no.iterrows():
        assert np.array_equal(n_sed[i], s_sed[srow[(row.CLASS, row.SNID)]])
        old = sidx[(row.CLASS, row.SNID)]
        if old >= 0:
            assert np.array_equal(n_sh[row.HOST_INDEX], s_sh[old])
            assert n_b.BULGE_SUM_HST[row.HOST_INDEX] == s_b.BULGE_SUM_HST[old]
    assert json.loads((new / "BULGE.json").read_text())["n_hosts"] == nh_new


def test_subset_refuses_existing_output_and_unknown_class(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "x"
    out.mkdir()
    with pytest.raises(FileExistsError):
        subset_dataset(dataset, out, log=lambda m: None)
    with pytest.raises(ValueError):
        subset_dataset(dataset, tmp_path / "y", classes=["TDE"], log=lambda m: None)


def test_subset_by_ids(dataset: Path, tmp_path: Path) -> None:
    """--ids keeps exactly the listed objects (a dashboard selection) and records the list."""
    models = list(SIZES)
    first = sorted(_read(dataset, GEN, models[0], "HEAD").SNID.astype(str))[:3]
    other = sorted(_read(dataset, GEN, models[1], "HEAD").SNID.astype(str))[:1]
    out = tmp_path / "SEL"
    logs: list[str] = []
    info = subset_dataset(dataset, out, ids=[*first, *other, "no-such-id"], log=logs.append)
    assert set(info["classes"]) == {models[0], models[1]}  # classes without listed objects: none
    assert sorted(_read(out, "SEL", models[0], "HEAD").SNID.astype(str)) == first
    assert _read(out, "SEL", models[1], "HEAD").SNID.astype(str).tolist() == other
    assert (out / "A_SUBSET_IDS.txt").read_text().split() == sorted([*first, *other, "no-such-id"])
    assert any("1 listed objects are not in" in m for m in logs)
    assert "listed objects (A_SUBSET_IDS.txt)" in (out / "A_HISTORY.TXT").read_text()
    meta = json.loads((out / "A_DATASET.json").read_text())
    assert meta["subset_of"]["ids_file"] == "A_SUBSET_IDS.txt"
    import yaml

    step = yaml.safe_load((out / "A_RECIPE.yaml").read_text())["steps"][-1]
    assert step["kind"] == "subset" and len(step["options"]["ids"]) == 5  # rebuild keeps them
    with pytest.raises(ValueError, match="none of the"):
        subset_dataset(dataset, tmp_path / "SEL2", ids=["nope"], log=lambda m: None)
