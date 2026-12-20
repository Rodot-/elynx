"""Make a smaller dataset from an existing one: the same objects, fewer of them.

``elynx subset SRC OUT --per-class 1000`` copies up to ``per_class`` objects of every class, chosen
at random with a fixed seed, with all their rows: HEAD, PHOT (every survey, real and made-up) and
TRUEGRID, their host images, survey cards and made-up survey files. No value is changed or
recomputed; only the PHOT row pointers (``PTROBS_MIN``/``PTROBS_MAX``) are renumbered for the new
row order. The new dataset is Parquet only.

It records where it came from in ``A_DATASET.json`` (``subset_of``), ``A_HISTORY.TXT`` and each
class README.
"""

from __future__ import annotations

import json
import shutil
import zlib
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from elynx import recipe

BATCH_ROWS = 1_000_000
TABLES = ("HEAD", "PHOT", "TRUEGRID")
TOP_FILES = (
    "A_FORMAT.TXT",
    "A_MODEL_SUMMARY.TXT",
    "A_MODEL_SUMMARY.json",
    "classid_gentype_map.csv",
)
TOP_FOLDERS = ("A_SURVEYS", "A_CARDS")


def choose_snids(snids: np.ndarray, per_class: int, seed: int, model: str) -> np.ndarray:
    """The SNIDs kept for one class, in their original order.

    Parameters
    ----------
    snids : numpy.ndarray
        All SNIDs of the class, in file order.
    per_class : int
        Most objects to keep; classes with fewer keep all of them.
    seed : int
        Seed of the choice. The same seed and class always give the same objects.
    model : str
        Class (model folder) name; part of the seed, so classes are chosen independently.

    Returns
    -------
    numpy.ndarray
    """
    snids = np.asarray(snids)
    if len(snids) <= per_class:
        return snids
    rng = np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(model.encode())]))
    keep = np.sort(rng.choice(len(snids), per_class, replace=False))
    return snids[keep]


def _metadata(schema: pa.Schema, note: dict) -> dict:
    meta = dict(schema.metadata or {})
    meta[b"SUBSET_OF"] = json.dumps(note).encode()
    return meta


def _copy_rows(files: list[Path], out: Path, keep: pa.Array, note: dict) -> int:
    """Stream the rows of ``files`` whose SNID is in ``keep`` into one Parquet file."""
    writer = None
    n = 0
    try:
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=BATCH_ROWS):
                sel = batch.filter(pc.is_in(batch.column("SNID"), value_set=keep))
                if writer is None:
                    schema = pf.schema_arrow.with_metadata(_metadata(pf.schema_arrow, note))
                    writer = pq.ParquetWriter(out, schema)
                if sel.num_rows:
                    writer.write_batch(sel)
                    n += sel.num_rows
        if writer is None:  # no files
            return 0
    finally:
        if writer is not None:
            writer.close()
    return n


def _renumber_pointers(head: pa.Table) -> pa.Table:
    """PTROBS for PHOT rows in HEAD order, with the one-row gap FITS files have between objects."""
    nobs = head.column("NOBS").to_numpy().astype(np.int64)
    start = np.concatenate([[1], np.cumsum(nobs + 1)[:-1] + 1])
    for name, values in (("PTROBS_MIN", start), ("PTROBS_MAX", start + nobs - 1)):
        i = head.schema.get_field_index(name)
        if i >= 0:
            head = head.set_column(i, name, pa.array(values, type=head.schema.field(i).type))
    return head


def _subset_class(
    src: Path,
    dst: Path,
    src_gen: str,
    gen: str,
    model: str,
    per_class: int,
    seed: int,
    note: dict,
    ids: set[str] | None = None,
) -> dict:
    pq_src = src / "parquet"
    heads = sorted(pq_src.glob("*_HEAD.parquet"))
    head = pa.concat_tables([pq.read_table(f) for f in heads], promote_options="default")
    if ids is not None:  # exactly the objects listed
        all_ids = head.column("SNID").to_numpy(zero_copy_only=False).astype(str)
        snids = head.column("SNID").to_numpy(zero_copy_only=False)[np.isin(all_ids, list(ids))]
    else:
        snids = choose_snids(head.column("SNID").to_numpy(), per_class, seed, model)
    keep = pa.array(snids, type=head.schema.field("SNID").type)
    head = head.filter(pc.is_in(head.column("SNID"), value_set=keep))
    head = _renumber_pointers(head)
    head = head.replace_schema_metadata(_metadata(head.schema, note))

    out = dst / "parquet"
    out.mkdir(parents=True)
    stem = f"{gen}_{model}-0001"
    pq.write_table(head, out / f"{stem}_HEAD.parquet")
    rows = {"HEAD": head.num_rows}
    for table in ("PHOT", "TRUEGRID", "HOSTSED", "SPEC"):
        files = sorted(pq_src.glob(f"*_{table}.parquet"))
        if files:
            rows[table] = _copy_rows(files, out / f"{stem}_{table}.parquet", keep, note)
    nobs = int(np.sum(head.column("NOBS").to_numpy()))
    if rows.get("PHOT", 0) != nobs:
        raise RuntimeError(f"{model}: {rows.get('PHOT')} PHOT rows but NOBS sums to {nobs}")

    kept = {str(s) for s in snids.tolist()}
    dump = src / f"{src_gen}_{model}.DUMP"
    if dump.exists():
        with dump.open() as fin, (dst / f"{gen}_{model}.DUMP").open("w") as fout:
            for line in fin:
                parts = line.split(None, 2)
                if line.startswith("SN:") and len(parts) > 1 and parts[1] not in kept:
                    continue
                fout.write(
                    line.replace(src_gen + "_", gen + "_", 1) if line.startswith("#") else line
                )
    (dst / f"{gen}_{model}.LIST").write_text(f"{stem}_HEAD.parquet\n")
    readme = src / f"{src_gen}_{model}.README"
    if readme.exists():
        text = readme.read_text()
        first, _, rest = text.partition("\n")
        line = (
            f"# SUBSET of {src_gen} ({note['date']}): {head.num_rows} of {note['n_source'][model]}"
            f" objects (per_class {per_class}, seed {seed}); Parquet only\n"
        )
        (dst / f"{gen}_{model}.README").write_text(f"# {gen}_{model}\n" + line + rest)
    return {
        "objects": head.num_rows,
        "of": note["n_source"][model],
        **{k.lower(): v for k, v in rows.items()},
    }


def _subset_host_images(src: Path, dst: Path, keys: set[tuple[str, int]], note: dict) -> dict:
    """Copy the host images of the kept objects, renumbering the hosts."""
    import pandas as pd

    objects = pd.read_parquet(src / "objects.parquet")
    hosts = pd.read_parquet(src / "hosts.parquet")
    n_src = len(hosts)
    mask = np.array(
        [(c, int(s)) in keys for c, s in zip(objects.CLASS, objects.SNID, strict=True)]
    )
    kept_rows = np.flatnonzero(mask)
    objects = objects[mask].reset_index(drop=True)
    used = np.unique(objects.HOST_INDEX[objects.HOST_INDEX >= 0].to_numpy(np.int64))
    new_index = np.full(n_src, -1, np.int64)
    new_index[used] = np.arange(len(used))
    hi = objects.HOST_INDEX.to_numpy(np.int64)
    objects["HOST_INDEX"] = np.where(hi >= 0, new_index[np.clip(hi, 0, None)], -1).astype(
        np.dtype(str(objects.HOST_INDEX.dtype))
    )
    hosts = hosts.iloc[used].reset_index(drop=True)
    hosts["HOST_INDEX"] = np.arange(len(used)).astype(np.dtype(str(hosts.HOST_INDEX.dtype)))
    dst.mkdir(parents=True)
    objects.to_parquet(dst / "objects.parquet", index=False)
    hosts.to_parquet(dst / "hosts.parquet", index=False)

    def slice_npy(name: str) -> None:
        a = np.load(src / name, mmap_mode="r")
        if a.shape[0] != n_src:
            raise RuntimeError(f"{name}: {a.shape[0]} rows, expected {n_src}")
        b = np.lib.format.open_memmap(
            dst / name, mode="w+", dtype=a.dtype, shape=(len(used), *a.shape[1:])
        )
        for i in range(0, len(used), 4096):
            b[i : i + 4096] = a[used[i : i + 4096]]
        b.flush()
        del b

    for f in sorted(src.glob("stamps_*.npy")):
        slice_npy(f.name)
    if (src / "BULGE.json").exists():  # colour gradients (issue #30)
        slice_npy("bulge_share.npy")
        b = pd.read_parquet(src / "bulge.parquet").iloc[used].reset_index(drop=True)
        b["HOST_INDEX"] = np.arange(len(used)).astype(np.dtype(str(b.HOST_INDEX.dtype)))
        b.to_parquet(dst / "bulge.parquet", index=False)
        if (src / "bulge_sed.npy").exists():
            np.save(
                dst / "bulge_sed.npy", np.load(src / "bulge_sed.npy", mmap_mode="r")[kept_rows]
            )
        binfo = json.loads((src / "BULGE.json").read_text())
        binfo.update(
            n_hosts=len(used),
            n_hosts_with_bulge=int(b.HAS_BULGE.sum()),
            subset_of=note,
        )
        if (dst / "bulge_sed.npy").exists():
            sed = np.load(dst / "bulge_sed.npy", mmap_mode="r")
            binfo["n_objects_with_bulge_sed"] = int(np.isfinite(sed).all(axis=1).sum())
        (dst / "BULGE.json").write_text(json.dumps(binfo, indent=1))
    for meta_file in sorted(src.glob("real_*.json")):
        source = meta_file.stem
        meta = json.loads(meta_file.read_text())
        t = pd.read_parquet(src / f"{source}.parquet")
        nb = len(meta["bands"])
        if len(t) != nb * n_src:
            raise RuntimeError(f"{source}.parquet: {len(t)} rows, expected {nb} x {n_src}")
        rows = (np.arange(nb)[:, None] * n_src + used[None, :]).ravel()  # band-major, as stored
        t = t.iloc[rows].reset_index(drop=True)
        t["HOST_INDEX"] = np.tile(np.arange(len(used)), nb).astype(
            np.dtype(str(t.HOST_INDEX.dtype))
        )
        t.to_parquet(dst / f"{source}.parquet", index=False)
        slice_npy(f"{source}.npy")
        slice_npy(f"{source}.mask.npy")
        meta["n_hosts"] = len(used)
        if "hosts_with_image" in meta:
            meta["hosts_with_image"] = (
                int(t.HAS_IMAGE.sum() // max(nb, 1)) if "HAS_IMAGE" in t else None
            )
        meta["subset_of"] = note
        (dst / meta_file.name).write_text(json.dumps(meta, indent=1))
    info_file = src / "HOSTIMG.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        info.update(n_objects=len(objects), n_hosts=len(used), subset_of=note)
        if "MATCH" in hosts:
            info["n_exact"] = int((hosts.MATCH == "exact").sum())
        (dst / "HOSTIMG.json").write_text(json.dumps(info, indent=1))
    if (src / "README").exists():
        shutil.copy2(src / "README", dst / "README")
    return {"objects": len(objects), "hosts": len(used), "of_hosts": n_src}


def subset_dataset(
    src: Path | str,
    out: Path | str,
    per_class: int = 1000,
    seed: int = 0,
    classes: list[str] | None = None,
    genversion: str | None = None,
    host_images: bool = True,
    ids: list[str] | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Write a smaller copy of a dataset (see the module docstring).

    Parameters
    ----------
    src : path
        Source dataset folder.
    out : path
        New dataset folder; must not exist.
    per_class : int, default 1000
        Most objects kept per class.
    seed : int, default 0
        Seed of the random choice.
    classes : list of str, optional
        Classes to keep (default: all).
    genversion : str, optional
        Name of the new dataset (default: the folder name).
    host_images : bool, default True
        Also copy the host images (``HOSTIMG/``) of the kept objects.
    ids : list of str, optional
        Keep exactly these objects (SNIDs) instead of a random choice; ``per_class`` and
        ``seed`` are then not used, and classes with none of them are left out. The list is
        saved in the new dataset as ``A_SUBSET_IDS.txt``.
    log : callable
        Progress messages.

    Returns
    -------
    dict
        Objects and rows kept per class, and the host-image counts.
    """
    src, out = Path(src), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists")
    meta = json.loads((src / "A_DATASET.json").read_text())
    src_gen = meta["genversion"]
    gen = genversion or out.name
    models = sorted(
        d.name[len(src_gen) + 1 :]
        for d in src.iterdir()
        if d.is_dir() and d.name.startswith(src_gen + "_") and (d / "parquet").is_dir()
    )
    if classes:
        missing = sorted(set(classes) - set(models))
        if missing:
            raise ValueError(f"classes not in {src_gen}: {missing}")
        models = [m for m in models if m in classes]
    id_set = {str(s).strip() for s in ids if str(s).strip()} if ids is not None else None
    if id_set is not None:
        found = set()
        with_ids = []
        for m in models:
            have = set()
            for f in (src / f"{src_gen}_{m}" / "parquet").glob("*_HEAD.parquet"):
                col = pq.read_table(f, columns=["SNID"]).column(0).to_pylist()
                have |= {str(s) for s in col} & id_set
            if have:
                with_ids.append(m)
                found |= have
        if not found:
            raise ValueError(f"none of the {len(id_set)} listed objects is in {src_gen}")
        if len(found) < len(id_set):
            log(f"  note: {len(id_set) - len(found)} listed objects are not in {src_gen}")
        models = with_ids
    n_source = {
        m: sum(
            pq.read_metadata(f).num_rows
            for f in (src / f"{src_gen}_{m}" / "parquet").glob("*_HEAD.parquet")
        )
        for m in models
    }
    date = datetime.now().isoformat(timespec="seconds")
    from elynx.pipeline import git_commit

    note = {
        "source": src_gen,
        "per_class": per_class,
        "seed": seed,
        "date": date,
        "git": git_commit(),
        "n_source": n_source,
    }
    if id_set is not None:
        note["ids_file"] = "A_SUBSET_IDS.txt"
    out.mkdir(parents=True)
    summary = {}
    for m in models:
        summary[m] = _subset_class(
            src / f"{src_gen}_{m}",
            out / f"{gen}_{m}",
            src_gen,
            gen,
            m,
            per_class,
            seed,
            note,
            ids=id_set,
        )
        log(
            f"[{m}] {summary[m]['objects']} of {summary[m]['of']} objects, "
            f"{summary[m].get('phot', 0)} PHOT rows"
        )

    for name in TOP_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    for name in TOP_FOLDERS:
        if (src / name).is_dir():
            shutil.copytree(src / name, out / name)

    hostimg = None
    if host_images and (src / "HOSTIMG" / "objects.parquet").exists():
        keys = set()
        for m in models:
            for f in (out / f"{gen}_{m}" / "parquet").glob("*_HEAD.parquet"):
                keys |= {
                    (m, int(s))
                    for s in pq.read_table(f, columns=["SNID"]).column("SNID").to_pylist()
                }
        hostimg = _subset_host_images(src / "HOSTIMG", out / "HOSTIMG", keys, note)
        log(
            f"[HOSTIMG] {hostimg['objects']} objects, "
            f"{hostimg['hosts']} of {hostimg['of_hosts']} hosts"
        )

    new_meta = dict(meta)
    new_meta["genversion"] = gen
    new_meta["formats"] = ["parquet"]
    new_meta["subset_of"] = {**note, "n_objects": {m: s["objects"] for m, s in summary.items()}}
    if not host_images:
        new_meta.pop("host_images", None)
        new_meta.pop("real_host_images", None)
    (out / "A_DATASET.json").write_text(json.dumps(new_meta, indent=1))
    n_kept = sum(s["objects"] for s in summary.values())
    history = (src / "A_HISTORY.TXT").read_text() if (src / "A_HISTORY.TXT").exists() else ""
    history += (
        f"{date} SUBSET of {src_gen} as {gen} (git {note['git']}): "
        f"{n_kept} of {sum(n_source.values())} objects, "
        + (
            f"the {len(id_set)} listed objects (A_SUBSET_IDS.txt)"
            if id_set is not None
            else f"up to {per_class} per class, seed {seed}"
        )
        + "; Parquet only; no values changed\n"
    )
    (out / "A_HISTORY.TXT").write_text(history)
    if id_set is not None:
        (out / "A_SUBSET_IDS.txt").write_text("\n".join(sorted(id_set)) + "\n")
    recipe.copy_recipe(src, out)
    recipe.record_done(
        out,
        "subset",
        {
            "source": src_gen,
            "per_class": per_class,
            "seed": seed,
            "classes": classes,
            "genversion": gen,
            "host_images": host_images,
            # the exact list, so `elynx rebuild` keeps the same objects (also in A_SUBSET_IDS.txt)
            "ids": sorted(id_set) if id_set is not None else None,
        },
        made={m: s["objects"] for m, s in summary.items()},
        data=False,
        log=log,
    )
    log(f"{gen}: {n_kept} objects in {len(models)} classes")
    return {"classes": summary, "host_images": hostimg}
