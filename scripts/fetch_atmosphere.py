"""Download the atmosphere transmission curves used by made-up ground surveys (issue #55).

* Rubin standard atmosphere at airmass 1.0 (MODTRAN, D. Burke 2010), from the ``lsst/throughputs``
  repository: 250-1200 nm.
* Gemini ATRAN near-infrared transmission for Cerro Pachon (Lord 1992), for water vapour columns
  of 2.3, 4.3, 7.6 and 10 mm and airmasses 1.0, 1.5 and 2.0: 0.9-5.6 micron. The 0.2 Angstrom files
  are averaged into 5 Angstrom bins, which is much finer than any filter.

Writes ``<data>/passbands/atmosphere/`` (about 1 MB in all). Run once per machine::

    python scripts/fetch_atmosphere.py [--data DIR]
"""

from __future__ import annotations

import argparse
import io
import time
import urllib.request
from pathlib import Path

import numpy as np

RUBIN_URL = "https://raw.githubusercontent.com/lsst/throughputs/main/atmos/atmos_10.dat"
GEMINI_URL = (
    "http://www.gemini.edu/sciops/ObsProcess/obsConstraints/atm-models/cptrans_zm_{w}_{x}.dat"
)
GEMINI_WATER = ["23", "43", "76", "100"]  # mm x 10
GEMINI_AIRMASS = ["10", "15", "20"]  # airmass x 10
BIN_A = 5.0


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "elynx-data-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main() -> None:
    from elynx import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA_DIR, help="elynx data folder")
    args = ap.parse_args()
    out = args.data / "passbands" / "atmosphere"
    out.mkdir(parents=True, exist_ok=True)

    rubin = out / "rubin_atmos_10.dat"
    if not rubin.exists():
        rubin.write_bytes(_get(RUBIN_URL))
        print(f"wrote {rubin}")
    for w in GEMINI_WATER:
        for x in GEMINI_AIRMASS:
            dest = out / f"gemini_cp_{w}_{x}.dat"
            if dest.exists():
                continue
            tab = np.loadtxt(io.BytesIO(_get(GEMINI_URL.format(w=w, x=x))))
            wave = tab[:, 0] * 1e4  # micron -> Angstrom
            edges = np.arange(np.floor(wave[0]), wave[-1] + BIN_A, BIN_A)
            idx = np.digitize(wave, edges) - 1
            n = np.bincount(idx)
            ok = n > 0
            mean_t = np.bincount(idx, tab[:, 1])[ok] / n[ok]
            mid = (edges[:-1] + 0.5 * BIN_A)[: len(n)][ok]
            header = (
                "Gemini ATRAN transmission, Cerro Pachon, water vapour "
                f"{int(w) / 10:g} mm, airmass {int(x) / 10:g} "
                f"(Lord 1992; {GEMINI_URL.format(w=w, x=x)}), averaged in {BIN_A:g} A bins\n"
                "wavelength_A transmission"
            )
            np.savetxt(dest, np.column_stack([mid, mean_t]), fmt="%.1f %.5f", header=header)
            print(f"wrote {dest}")
            time.sleep(2)  # be polite to the server


if __name__ == "__main__":
    main()
