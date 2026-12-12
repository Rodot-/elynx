#!/usr/bin/env python
"""Politely fetch a per-exposure ZTF observation log from the IRSA TAP service.

The IRSA table ``ztf.ztf_current_meta_sci`` holds one row per CCD quadrant.  We
aggregate it server-side to one row per (exposure, field, filter) in weekly
chunks, run sequentially with a pause between requests, and write one CSV per
chunk so the job can be resumed.  Finally the chunks are merged into a parquet
file with field-centre coordinates from ``ZTF_Fields.txt``.

Usage
-----
    python scripts/fetch_ztf_obslog.py --start 2019-01-01 --end 2022-01-01
"""

import argparse
import io
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from astropy.time import Time

TAP_URL = "https://irsa.ipac.caltech.edu/TAP/sync"
QUERY = (
    "SELECT expid, field, fid, MIN(obsjd) AS obsjd, MAX(exptime) AS exptime, "
    "AVG(maglimit) AS maglim, AVG(seeing) AS seeing, AVG(airmass) AS airmass, "
    "COUNT(*) AS nquad FROM ztf.ztf_current_meta_sci "
    "WHERE obsjd >= {jd0} AND obsjd < {jd1} AND imgtypecode = 'o' "
    "GROUP BY expid, field, fid"
)
FILTER_MAP = {1: "g", 2: "r", 3: "i"}


def data_dir() -> Path:
    """elynx's data folder: $ELYNX_DATA_DIR, else the project's data/ (as elynx itself does)."""
    return Path(os.environ.get("ELYNX_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))


def fetch_chunk(jd0, jd1, retries=4):
    data = urllib.parse.urlencode(
        {"QUERY": QUERY.format(jd0=jd0, jd1=jd1), "FORMAT": "csv"}
    ).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                TAP_URL, data=data, headers={"User-Agent": "elynx-research-sim"}
            )
            with urllib.request.urlopen(req, timeout=900) as resp:
                return pd.read_csv(io.BytesIO(resp.read()))
        except Exception as err:  # noqa: BLE001
            wait = 60 * (attempt + 1)
            print(f"  attempt {attempt + 1} failed ({err}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed chunk {jd0}-{jd1}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2022-01-01")
    parser.add_argument("--chunk-days", type=float, default=7.0)
    parser.add_argument("--pause", type=float, default=10.0, help="seconds between requests")
    parser.add_argument(
        "--outdir", default=str(data_dir() / "ztf"), help="default: $ELYNX_DATA_DIR/ztf"
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    chunkdir = outdir / "chunks"
    chunkdir.mkdir(parents=True, exist_ok=True)

    jd = Time(args.start).jd
    jd_end = Time(args.end).jd
    while jd < jd_end:
        jd1 = min(jd + args.chunk_days, jd_end)
        fname = chunkdir / f"ztf_exp_{jd:.1f}_{jd1:.1f}.csv"
        if not fname.exists():
            t = time.time()
            df = fetch_chunk(jd, jd1)
            df.to_csv(fname, index=False)
            print(
                f"{Time(jd, format='jd').iso[:10]}: {len(df)} exposures ({time.time() - t:.0f}s)",
                flush=True,
            )
            time.sleep(args.pause)
        jd = jd1

    # Merge and attach field centres.
    df = pd.concat([pd.read_csv(f) for f in sorted(chunkdir.glob("*.csv"))], ignore_index=True)
    fields = pd.read_csv(
        outdir / "ZTF_Fields.txt",
        sep=r"\s+",
        comment="%",
        header=None,
        usecols=[0, 1, 2],
        names=["field", "ra", "dec"],
    )
    df = df.merge(fields, on="field", how="left").dropna(subset=["ra", "dec"])
    df["filter"] = df["fid"].map(FILTER_MAP)
    df["obsmjd"] = df["obsjd"] - 2400000.5
    df = df.drop_duplicates("expid").sort_values("obsmjd").reset_index(drop=True)
    out = outdir / f"ztf_obslog_{args.start}_{args.end}.parquet"
    df.to_parquet(out)
    print(f"Wrote {len(df)} exposures to {out}")


if __name__ == "__main__":
    main()
