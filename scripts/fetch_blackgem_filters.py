"""Download BlackGEM's measured filter curves (Groot et al. 2024, PASP 136, 115003; issue #36).

The paper's appendix gives, in 5 nm bins:

* Table 4: the filter transmission alone;
* Table 5: the whole system from the top of the atmosphere at zenith (filter, mirrors, lenses,
  detector and atmosphere). elynx uses this one, like the SVO curves of ATLAS.

Both are read from the paper's arXiv HTML version (one request) and written as two-column text
files (wavelength in Angstrom, transmission 0-1) to ``<data>/passbands/BlackGEM/``:
``system_<band>.dat`` and ``filter_<band>.dat`` for the bands u, g, q, r, i, z (about 30 kB).
Run once per machine::

    python scripts/fetch_blackgem_filters.py [--data DIR]
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://arxiv.org/html/2405.18923v4"
BANDS = ["u", "g", "q", "r", "i", "z"]


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "elynx-data-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def parse_tables(html: str) -> dict[str, pd.DataFrame]:
    """Find Tables 4 and 5 (each printed in two halves) in the paper's HTML.

    Parameters
    ----------
    html : str
        The arXiv HTML page.

    Returns
    -------
    dict
        ``{"filter": table 4, "system": table 5}``, each with columns ``wave_nm`` and the bands,
        transmission in percent.

    Raises
    ------
    ValueError
        If the tables are not found as expected.
    """
    curves = []
    for t in pd.read_html(io.StringIO(html)):
        if t.shape[1] == 7 and "nm" in str(t.columns[0]):
            t = t.copy()
            t.columns = ["wave_nm", *BANDS]
            curves.append(t.astype(float))
    if len(curves) != 4:
        raise ValueError(f"expected 4 half-tables of filter curves, found {len(curves)}")
    out = {
        "filter": pd.concat(curves[:2], ignore_index=True),
        "system": pd.concat(curves[2:], ignore_index=True),
    }
    for name, t in out.items():
        if not np.all(np.diff(t["wave_nm"]) > 0) or len(t) != 147:
            raise ValueError(f"table {name}: unexpected wavelengths")
    # the system includes the filter, so it can never be higher
    if np.any(out["system"][BANDS].to_numpy() > out["filter"][BANDS].to_numpy() + 0.5):
        raise ValueError("system transmission above filter transmission: tables swapped?")
    return out


def main() -> None:
    from elynx import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA_DIR, help="elynx data folder")
    args = ap.parse_args()
    out = args.data / "passbands" / "BlackGEM"
    if all((out / f"system_{b}.dat").exists() for b in BANDS):
        print(f"already there: {out}")
        return
    tables = parse_tables(_get(URL).decode("utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        for b in BANDS:
            dest = out / f"{name}_{b}.dat"
            data = np.column_stack([t["wave_nm"] * 10.0, t[b] / 100.0])
            header = f"BlackGEM {b} {name} transmission, Groot et al. 2024 ({URL})\nwave_A trans"
            np.savetxt(dest, data, fmt="%.2f %.5f", header=header)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
