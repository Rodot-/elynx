#!/usr/bin/env python
"""Politely fetch the SkyMapper DR4 exposure list (one row per survey image).

The public SkyMapper TAP service (https://api.skymapper.nci.org.au/public/tap/) holds
``dr4.images``: one row per exposure, 2014-2021, with the pointing, filter, exposure time,
seeing, sky level and zero point. We keep the Main Survey (``ms``) and Shallow Survey
(``fs``) images, fetch them in chunks of nights one request at a time with a pause between
requests, keep one CSV per chunk so the job can be resumed, then merge them into
``$ELYNX_DATA_DIR/skymapper/skymapper_dr4_visits.parquet`` (about 10 MB).

Usage
-----
    python scripts/fetch_skymapper_visits.py
"""

import argparse
import io
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

TAP_URL = "https://api.skymapper.nci.org.au/public/tap/sync"
COLUMNS = (
    "image_id, night_mjd, date, ra, decl, exp_time, airmass, filter, image_type, img_qual, "
    "fwhm_mean, background, zpapprox"
)
QUERY = (
    "SELECT {cols} FROM dr4.images WHERE night_mjd >= {n0} AND night_mjd < {n1} "
    "AND image_type IN ('ms', 'fs')"
)
FIRST_NIGHT, LAST_NIGHT = 56700, 59500  # DR4 runs 2014-03 to 2021-09


def data_dir() -> Path:
    """elynx's data folder: $ELYNX_DATA_DIR, else the project's data/ (as elynx itself does)."""
    return Path(os.environ.get("ELYNX_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))


def fetch_chunk(n0: int, n1: int, retries: int = 4) -> pd.DataFrame:
    """One TAP request for the survey images taken on nights ``n0 <= night_mjd < n1``."""
    data = urllib.parse.urlencode(
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "QUERY": QUERY.format(cols=COLUMNS, n0=n0, n1=n1),
        }
    ).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                TAP_URL, data=data, headers={"User-Agent": "elynx-research-sim"}
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                return pd.read_csv(io.BytesIO(resp.read()))
        except Exception as err:  # network errors: wait longer each time, then retry
            print(f"  attempt {attempt + 1} failed: {err}", flush=True)
            time.sleep(60 * (attempt + 1))
    raise RuntimeError(f"failed nights {n0}-{n1}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chunk-nights", type=int, default=100)
    parser.add_argument("--pause", type=float, default=10.0, help="seconds between requests")
    parser.add_argument(
        "--outdir",
        default=str(data_dir() / "skymapper"),
        help="default: $ELYNX_DATA_DIR/skymapper",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    chunkdir = outdir / "chunks"
    chunkdir.mkdir(parents=True, exist_ok=True)
    for n0 in range(FIRST_NIGHT, LAST_NIGHT, args.chunk_nights):
        n1 = n0 + args.chunk_nights
        fname = chunkdir / f"skymapper_dr4_{n0}_{n1}.csv"
        if fname.exists():
            continue
        t = time.time()
        df = fetch_chunk(n0, n1)
        df.to_csv(fname, index=False)
        print(f"nights {n0}-{n1}: {len(df)} images ({time.time() - t:.0f}s)", flush=True)
        time.sleep(args.pause)

    df = pd.concat([pd.read_csv(f) for f in sorted(chunkdir.glob("*.csv"))], ignore_index=True)
    df = df.drop_duplicates("image_id").sort_values("date").reset_index(drop=True)
    out = outdir / "skymapper_dr4_visits.parquet"
    df.to_parquet(out)
    print(f"Wrote {len(df)} images to {out}")


if __name__ == "__main__":
    main()
