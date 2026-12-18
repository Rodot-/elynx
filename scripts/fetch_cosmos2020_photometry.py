#!/usr/bin/env python
"""Politely fetch the 37-band COSMOS2020 photometry of the host library's galaxies (IRSA TAP).

The host spectra (issue #78) are fitted to this photometry.  For every galaxy in
``cosmos2020_hostlib.parquet`` this fetches the 2" aperture fluxes and errors in 37 bands (GALEX
FUV to IRAC 4.5 um; IRAC and GALEX are total fluxes), the aperture-to-total offset
``total_off2`` and the Milky Way E(B-V) ``ebv_mw``.  The same cuts and RA stripes as
``fetch_cosmos2020_hosts.py`` are used, one request at a time, and the result is written to
``$ELYNX_DATA_DIR/hosts/cosmos2020_photometry.parquet``.  Fluxes are in microjansky.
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

#: Bands with 2" aperture fluxes (column prefix in the catalogue).
APER_BANDS = (
    ["cfht_u", "cfht_ustar"]
    + [f"hsc_{b}" for b in "grizy"]
    + [f"uvista_{b}" for b in ("y", "j", "h", "ks", "nb118")]
    + [f"sc_{b}" for b in ("b", "gp", "v", "rp", "ip", "zp", "zpp")]
    + [
        f"sc_{b}"
        for b in (
            "ib427", "ib464", "ia484", "ib505", "ia527", "ib574",
            "ia624", "ia679", "ib709", "ia738", "ia767", "ib827",
            "nb711", "nb816",
        )
    ]
)  # fmt: skip
#: Bands with total fluxes only.
TOTAL_BANDS = ["irac_ch1", "irac_ch2", "galex_fuv", "galex_nuv"]
BANDS = APER_BANDS + TOTAL_BANDS

COLS = ", ".join(
    ["id", "total_off2", "ebv_mw"]
    + [f"{b}_flux_aper2, {b}_fluxerr_aper2" for b in APER_BANDS]
    + [f"{b}_flux, {b}_fluxerr" for b in TOTAL_BANDS]
)
# Same cuts as fetch_cosmos2020_hosts.py, so the rows match the host library.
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


def fetch(
    ra0: float, ra1: float, imax: float, retries: int = 4, where: str | None = None
) -> pd.DataFrame:
    """One RA stripe of the photometry, retrying with a growing pause."""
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
    chunks = out / "cosmos2020_photometry_chunks"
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
    libs = [out / f"cosmos2020_hostlib{s}.parquet" for s in ("", "_highz")]
    if libs[0].exists():
        ids = pd.concat([pd.read_parquet(f, columns=["id"])["id"] for f in libs if f.exists()])
        df = df[df["id"].isin(ids)].reset_index(drop=True)
        print(f"{len(df)} of {len(ids)} host-library galaxies have photometry")
    df.to_parquet(out / "cosmos2020_photometry.parquet")
    print(f"Wrote {len(df)} galaxies, {len(BANDS)} bands")


if __name__ == "__main__":
    main()
