"""Remove PHOT rows with non-finite FLUXCAL/FLUXCALERR from an elynx dataset (bug fixed after TRAIN_03).

Usage: python scripts/drop_nan_rows.py DATASET REMOVED.csv [--apply BACKUP_DIR]
Without --apply nothing in the dataset changes. New HEAD/PHOT files are written to a temporary folder,
checked against the old ones, and only moved into place if every chunk passes.
"""

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits

from elynx.io import chunk_stems, read_chunk, read_provenance, write_frames
from elynx.pipeline import _history, _now, git_commit

ds, csv, apply = Path(sys.argv[1]), Path(sys.argv[2]), "--apply" in sys.argv
if apply:
    backup = Path(sys.argv[sys.argv.index("--apply") + 1]) / ds.name
    backup.mkdir(parents=True)
CNT = ["PTROBS_MIN", "PTROBS_MAX", "NOBS"]
work, removed = [], []
for mdir in sorted(p for p in ds.iterdir() if p.is_dir()):
    for stem in chunk_stems(mdir):
        f = pd.read_parquet(
            mdir / "parquet" / f"{stem}_PHOT.parquet", columns=["FLUXCAL", "FLUXCALERR"]
        )
        if not np.isfinite(f.to_numpy()).all():
            work.append((mdir, stem))
print(len(work), "chunks affected")
staged = []
for mdir, stem in work:
    ch = read_chunk(mdir, stem)
    head, phot = ch["head"], ch["phot"]
    bad = ~np.isfinite(phot[["FLUXCAL", "FLUXCALERR"]].to_numpy()).all(axis=1)
    b = phot[bad]
    assert (b["PHOTFLAG"] == 0).all(), "a removed row carries a flag"
    removed.append(b.assign(MODEL=mdir.name, CHUNK=stem))
    new, h = phot[~bad].reset_index(drop=True), head.copy()
    for lab, g in b.groupby("SURVEY"):
        n = g.groupby("SNID").size().reindex(h["SNID"]).fillna(0).astype(int).to_numpy()
        h[f"NOBS_{lab}"] = h[f"NOBS_{lab}"] - n
        h["NOBS"] = h["NOBS"] - n
    tmp = mdir / ".nanfix_tmp"
    write_frames(h, new, None, tmp, stem, ch["format"], ch["provenance"])
    for x in ("HEAD", "PHOT"):  # datasets made before version stamps: do not add one
        q = tmp / "parquet" / f"{stem}_{x}.parquet"
        if "ELYNXVER" not in read_provenance(mdir / "parquet" / q.name):
            t = pq.read_table(q)
            pq.write_table(
                t.replace_schema_metadata(
                    {k: v for k, v in t.schema.metadata.items() if k != b"ELYNXVER"}
                ),
                q,
            )
    # ---- checks of the new files
    n2 = pd.read_parquet(tmp / "parquet" / f"{stem}_PHOT.parquet")
    h2 = pd.read_parquet(tmp / "parquet" / f"{stem}_HEAD.parquet")
    h1 = pd.read_parquet(mdir / "parquet" / f"{stem}_HEAD.parquet")
    p1 = pd.read_parquet(mdir / "parquet" / f"{stem}_PHOT.parquet")
    pd.testing.assert_frame_equal(n2.reset_index(drop=True), p1[~bad].reset_index(drop=True))
    chg = CNT + [f"NOBS_{x}" for x in b["SURVEY"].unique()]
    pd.testing.assert_frame_equal(h1.drop(columns=chg), h2.drop(columns=chg))
    assert list(h1.columns) == list(h2.columns) and (h1.dtypes == h2.dtypes).all()
    for x in ("HEAD", "PHOT"):
        old_p, new_p = (
            read_provenance(r / "parquet" / f"{stem}_{x}.parquet") for r in (mdir, tmp)
        )
        assert old_p == new_p
        old_f, new_f = (read_provenance(r / f"{stem}_{x}.FITS.gz") for r in (mdir, tmp))
        assert old_f == new_f
    size = n2.groupby("SNID").size().reindex(h2["SNID"]).fillna(0).to_numpy()
    assert (h2["NOBS"].to_numpy() == size).all()
    assert (h2["NOBS"] == h2["PTROBS_MAX"] - h2["PTROBS_MIN"] + 1).all()
    with (
        fits.open(tmp / f"{stem}_HEAD.FITS.gz") as a,
        fits.open(tmp / f"{stem}_PHOT.FITS.gz") as c,
        fits.open(mdir / f"{stem}_PHOT.FITS.gz") as o,
        fits.open(mdir / f"{stem}_HEAD.FITS.gz") as oh,
    ):
        hd, pd2 = a[1].data, c[1].data
        assert len(pd2) == len(o[1].data) - len(b) and len(hd) == len(oh[1].data)
        assert (hd["NOBS"] == h2["NOBS"].to_numpy()).all() and (
            hd["PTROBS_MIN"] == h2["PTROBS_MIN"].to_numpy()
        ).all()
        obs = pd2["MJD"] > -700
        assert np.isfinite(pd2["FLUXCAL"][obs]).all() and np.isfinite(pd2["FLUXCALERR"][obs]).all()
        assert np.array_equal(pd2["FLUXCAL"][obs], n2["FLUXCAL"].to_numpy())
        assert [x.name for x in a[1].columns] == [x.name for x in oh[1].columns]
    # ---- DUMP: edit only the count columns of the changed objects
    staged.append((mdir, stem, tmp, h2, b))
rem = pd.concat(removed)
print(
    len(rem), "rows from", rem["SNID"].nunique(), "objects;", rem.groupby("MODEL").size().to_dict()
)
rem.to_csv(csv, index=False)
if not apply:
    for d in {s[2] for s in staged}:
        shutil.rmtree(d)
    sys.exit("dry run: all checks passed, dataset unchanged")

for mdir, stem, _, _, _ in staged:  # copy every file that will be replaced
    files = [mdir / f"{stem}_{x}.FITS.gz" for x in ("HEAD", "PHOT")]
    files += [mdir / "parquet" / f"{stem}_{x}.parquet" for x in ("HEAD", "PHOT")]
    files += [mdir / f"{mdir.name}.DUMP", mdir / f"{mdir.name}.README"]
    for q in files:
        dst = backup / q.relative_to(ds)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(q, dst)
if (ds / "A_HISTORY.TXT").exists():
    shutil.copy2(ds / "A_HISTORY.TXT", backup / "A_HISTORY.TXT")

date, git = _now(), git_commit()
_history(
    ds,
    f"FIX START {date} git={git}: removing rows with NaN FLUXCAL/FLUXCALERR "
    f"(scripts/drop_nan_rows.py)",
)
for mdir, stem, tmp, _, _ in staged:
    for x in ("PHOT", "HEAD"):
        os.replace(tmp / f"{stem}_{x}.FITS.gz", mdir / f"{stem}_{x}.FITS.gz")
        os.replace(
            tmp / "parquet" / f"{stem}_{x}.parquet", mdir / "parquet" / f"{stem}_{x}.parquet"
        )
for mdir in sorted({s[0] for s in staged}):
    shutil.rmtree(mdir / ".nanfix_tmp")
    mine = [s for s in staged if s[0] == mdir]
    dump = mdir / f"{mdir.name}.DUMP"
    heads = pd.concat([s[3] for s in mine]).set_index("SNID")
    ids = set(pd.concat([s[4] for s in mine])["SNID"])
    out, names = [], None
    for ln in dump.read_text().splitlines():
        tok = ln.split(" ")
        if ln.startswith("VARNAMES:"):
            names = tok[1:]
        elif ln.startswith("SN:") and tok[1] in ids:
            assert len(tok) == len(names) + 1
            for k, name in enumerate(names):
                if name == "NOBS" or name.startswith("NOBS_"):
                    tok[k + 1] = str(int(heads.loc[tok[1], name]))
            ln = " ".join(tok)
        out.append(ln)
    tmpf = dump.with_suffix(".DUMP.tmp")
    tmpf.write_text("\n".join(out) + "\n")
    os.replace(tmpf, dump)
    n = sum(len(s[4]) for s in mine)
    rd = mdir / f"{mdir.name}.README"
    lines = rd.read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("{"))
    lines.insert(
        k,
        f"# FIXED {date} (git {git}): removed {n} rows with NaN FLUXCAL/FLUXCALERR; NOBS, "
        f"PTROBS and DUMP updated",
    )
    rd.write_text("\n".join(lines) + "\n")
_history(
    ds,
    f"FIX END   {_now()} removed {len(rem)} rows from {rem['SNID'].nunique()} objects in "
    f"{len(staged)} chunks",
)
print("applied")
