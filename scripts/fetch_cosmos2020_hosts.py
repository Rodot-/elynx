#!/usr/bin/env python
"""Politely fetch a host-galaxy library from the public COSMOS2020 Classic catalogue (IRSA TAP).

COSMOS2020 (Weaver et al. 2022) is deep (i ~ 27) with photometric redshifts, stellar masses
and star-formation rates out to z > 4, which makes it a good public substitute for the
(NERSC-only) cosmoDC2-based ELAsTiCC HOSTLIB.  Rows are fetched in RA stripes, one
request at a time, and merged into ``data/hosts/cosmos2020_hostlib.parquet``.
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
COLS = (
    "id, ra, dec, flux_radius, lp_zpdf, lp_zpdf_l68, lp_zpdf_u68, lp_mass_med, "
    "lp_sfr_med, lp_type, "
    "cfht_u_mag_auto, hsc_g_mag_auto, hsc_r_mag_auto, hsc_i_mag_auto, hsc_z_mag_auto, "
    "hsc_y_mag_auto, "
    "uvista_y_mag_auto, uvista_j_mag_auto, uvista_h_mag_auto, uvista_ks_mag_auto"
)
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


def data_dir() -> Path:
    """elynx's data folder: $ELYNX_DATA_DIR, else the project's data/ (as elynx itself does)."""
    return Path(os.environ.get("ELYNX_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))


def fetch(ra0, ra1, imax, retries=4, where=None):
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--imax", type=float, default=27.0)
    p.add_argument(
        "--zmax",
        type=float,
        default=10.0,
        help="also fetch galaxies from z = 4.6 up to this (4.6: none)",
    )
    p.add_argument("--stripe", type=float, default=0.1)
    p.add_argument("--pause", type=float, default=10.0)
    p.add_argument(
        "--outdir", default=str(data_dir() / "hosts"), help="default: $ELYNX_DATA_DIR/hosts"
    )
    a = p.parse_args()
    out = Path(a.outdir)
    chunks = out / "cosmos2020_chunks"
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
    # Below z = 4.6 and above it go to separate files, so adding the high-z galaxies leaves the
    # main file (and the order of its rows after sorting, hence seeded runs) unchanged.
    for pattern, name in (
        ("ra_*.csv", "cosmos2020_hostlib"),
        ("highz_*.csv", "cosmos2020_hostlib_highz"),
    ):
        files = sorted(chunks.glob(pattern))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df = df.drop_duplicates("id").reset_index(drop=True)
        df.to_parquet(out / f"{name}.parquet")
        print(f"Wrote {len(df)} galaxies to {name}.parquet")


if __name__ == "__main__":
    main()
