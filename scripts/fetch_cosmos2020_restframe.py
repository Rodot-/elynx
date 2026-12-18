#!/usr/bin/env python
"""Fetch rest-frame U, V, J flux densities (EAZY) for the COSMOS2020 host library.

Used to flag post-starburst ("young quiescent") hosts with the UVJ selection of
Whitaker et al. (2012): quiescent box U-V > 0.8 (V-J) + 0.7, U-V > 1.3, V-J < 1.5, and
young if V-J < 0.9. The rows are the same as ``scripts/fetch_cosmos2020_hosts.py`` (same
cuts, same RA stripes, one request at a time) and are written to
``$ELYNX_DATA_DIR/hosts/cosmos2020_restframe.parquet`` with columns ``id``, ``rest_uv``,
``rest_vj`` (AB colours; NaN where EAZY has no positive flux). The host library itself is
not changed.

Usage
-----
    python scripts/fetch_cosmos2020_restframe.py [--pause 10]
"""

import argparse
import io
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

TAP_URL = "https://irsa.ipac.caltech.edu/TAP/sync"
COLS = "id, ez_restu, ez_restv, ez_restj"
WHERE = (
    "flag_combined = 0 AND lp_type = 0 AND lp_zpdf > 0.001 AND lp_zpdf < 4.6 "
    "AND lp_mass_med > 6.5 AND hsc_i_mag_auto < {imax} AND ra >= {ra0} AND ra < {ra1}"
)
# Above z = 4.6 (issue #67): galaxies fade in i (the Lyman break moves past it), so a galaxy
# counts if it is brighter than imax in i or in y. Fetched in one query, in its own chunk file.
HIGHZ_WHERE = (
    "flag_combined = 0 AND lp_type = 0 AND lp_zpdf >= 4.6 AND lp_zpdf < {zmax} "
    "AND lp_mass_med > 6.5 AND (hsc_i_mag_auto < {imax} OR hsc_y_mag_auto < {imax})"
)


def fetch(
    ra0: float, ra1: float, imax: float, retries: int = 4, where: str | None = None
) -> pd.DataFrame:
    """One RA stripe from IRSA TAP, retried with growing pauses."""
    cond = where or WHERE.format(ra0=ra0, ra1=ra1, imax=imax)
    q = f"SELECT {COLS} FROM cosmos2020c WHERE " + cond
    data = urllib.parse.urlencode({"QUERY": q, "FORMAT": "csv"}).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                TAP_URL, data=data, headers={"User-Agent": "elynx-research-sim"}
            )
            with urllib.request.urlopen(req, timeout=1200) as resp:
                return pd.read_csv(io.BytesIO(resp.read()))
        except Exception as err:  # noqa: BLE001
            print(f"  attempt {attempt + 1} failed: {err}", flush=True)
            time.sleep(60 * (attempt + 1))
    raise RuntimeError(f"failed stripe {ra0}-{ra1}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--imax", type=float, default=27.0)
    p.add_argument(
        "--zmax",
        type=float,
        default=10.0,
        help="also fetch galaxies from z = 4.6 up to this (4.6: none)",
    )
    p.add_argument("--stripe", type=float, default=0.1)
    p.add_argument("--pause", type=float, default=10.0)
    a = p.parse_args()
    out = Path(os.environ.get("ELYNX_DATA_DIR", "data")) / "hosts"
    chunks = out / "cosmos2020_restframe_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    for ra0 in np.arange(149.3, 150.9, a.stripe):
        f = chunks / f"ra_{ra0:.2f}.csv"
        if f.exists():
            continue
        t = time.time()
        df = fetch(round(ra0, 3), round(ra0 + a.stripe, 3), a.imax)
        df.to_csv(f, index=False)
        print(f"RA {ra0:.2f}: {len(df)} galaxies ({time.time() - t:.0f}s)", flush=True)
        time.sleep(a.pause)
    f = chunks / f"highz_{a.zmax:g}.csv"
    if a.zmax > 4.6 and not f.exists():
        t = time.time()
        df = fetch(0, 0, a.imax, where=HIGHZ_WHERE.format(zmax=a.zmax, imax=a.imax))
        df.to_csv(f, index=False)
        print(f"z 4.6-{a.zmax:g}: {len(df)} galaxies ({time.time() - t:.0f}s)", flush=True)
    df = pd.concat([pd.read_csv(f) for f in sorted(chunks.glob("*.csv"))], ignore_index=True)
    df = df.drop_duplicates("id").reset_index(drop=True)
    num = {
        c: pd.to_numeric(df[c], errors="coerce").astype(float)
        for c in ("ez_restu", "ez_restv", "ez_restj")
    }
    u, v, j = (num[c].where(num[c] > 0) for c in ("ez_restu", "ez_restv", "ez_restj"))
    res = pd.DataFrame(
        {"id": df["id"], "rest_uv": -2.5 * np.log10(u / v), "rest_vj": -2.5 * np.log10(v / j)}
    )
    res.to_parquet(out / "cosmos2020_restframe.parquet")
    print(f"Wrote {len(res)} galaxies ({res['rest_vj'].notna().sum()} with U, V and J)")


if __name__ == "__main__":
    main()
