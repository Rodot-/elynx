#!/usr/bin/env python
"""Politely fetch the ZTF Bright Transient Survey sample and its ZTF light curves (issue #143).

1. The BTS catalogue (Fremling et al. 2020; Perley et al. 2020) from the BTS Sample Explorer:
   candidate transients with a peak at 19 mag or brighter that pass the BTS purity and quality
   cuts, with their TNS class and redshift.
2. Each object's ZTF g, r (and i) alert photometry, with non-detections, from ALeRCE's public API,
   one request at a time with a pause between requests. One small CSV per object is kept, so the
   job can be stopped and resumed.

Files go to ``$ELYNX_DATA_DIR/ztf_bts/`` (``catalog/bts_trans_19.csv`` and ``lc/<ZTFID>.csv.gz``);
nothing is redistributed with elynx.

Usage
-----
    python scripts/fetch_ztf_bts.py [--pause 1.0] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd

BTS_URL = ("https://sites.astro.caltech.edu/ztf/bts/explorer.php?subsample=trans&endpeakmag=19.0"
           "&quality=y&purity=y&format=csv")  # fmt: skip
ALERCE_URL = "https://api.alerce.online/ztf/v1/objects/{oid}/lightcurve"
AGENT = "elynx-benchmark (research; polite fetch)"
DET_COLS = ["mjd", "fid", "magpsf", "sigmapsf", "diffmaglim", "isdiffpos", "rb", "drb"]
NONDET_COLS = ["mjd", "fid", "diffmaglim"]


def get(url: str, tries: int = 4) -> bytes:
    """Download one URL, retrying with growing pauses.

    Parameters
    ----------
    url : str
    tries : int

    Returns
    -------
    bytes
    """
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))
    raise RuntimeError("unreachable")


def light_curve(raw: bytes) -> pd.DataFrame:
    """One object's detections and non-detections as one table.

    Parameters
    ----------
    raw : bytes
        ALeRCE's JSON answer.

    Returns
    -------
    DataFrame
        Columns ``mjd, fid, magpsf, sigmapsf, diffmaglim, isdiffpos, rb, drb, detected``.
    """
    d = json.loads(raw)
    det = pd.DataFrame(d.get("detections") or [], columns=None)
    det = det.reindex(columns=DET_COLS).assign(detected=True)
    non = pd.DataFrame(d.get("non_detections") or [])
    non = non.reindex(columns=NONDET_COLS).assign(detected=False)
    return pd.concat([det, non], ignore_index=True).sort_values("mjd")


def main() -> None:
    """Fetch the catalogue (if missing) and every light curve not fetched yet."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--limit", type=int, default=None, help="fetch at most this many")
    args = ap.parse_args()
    root = Path(os.environ.get("ELYNX_DATA_DIR", "data")) / "ztf_bts"
    (root / "catalog").mkdir(parents=True, exist_ok=True)
    (root / "lc").mkdir(exist_ok=True)
    cat_file = root / "catalog" / "bts_trans_19.csv"
    if not cat_file.exists():
        cat_file.write_bytes(get(BTS_URL))
    cat = pd.read_csv(cat_file)
    todo = [z for z in cat["ZTFID"] if not (root / "lc" / f"{z}.csv.gz").exists()]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(cat)} objects in the catalogue, {len(todo)} light curves to fetch")
    for k, oid in enumerate(todo, 1):
        try:
            lc = light_curve(get(ALERCE_URL.format(oid=oid)))
        except Exception as exc:  # noqa: BLE001 - one bad object must not stop the run
            print(f"{oid}: failed ({exc})")
        else:
            lc.to_csv(root / "lc" / f"{oid}.csv.gz", index=False)
        if k % 100 == 0:
            print(f"{k}/{len(todo)}", flush=True)
        time.sleep(args.pause)


if __name__ == "__main__":
    main()
