"""Download the published SNEMO coefficients of the SNfactory supernovae (Saunders et al. 2018).

One small file (68 kB) from the SNfactory SNEMO page, saved to ``$ELYNX_DATA_DIR/snemo``. Used by
the ``snemo`` model kind (class SNIa-SNEMO). Fetched once; run again with ``--force`` to replace.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

URL = "https://snfactory.lbl.gov/snemo/AllCoeffs_machinereadabletable.txt"


def data_dir() -> Path:
    """The elynx data folder (``ELYNX_DATA_DIR``, else the project's ``data``)."""
    env = os.environ.get("ELYNX_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    """Fetch the table unless it is already there."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="download again")
    args = ap.parse_args()
    out = data_dir() / "snemo" / "AllCoeffs_machinereadabletable.txt"
    if out.exists() and not args.force:
        print(f"already there: {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "elynx-simulation"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    out.write_bytes(data)
    print(f"wrote {out} ({len(data)} bytes, md5 {hashlib.md5(data).hexdigest()})")


if __name__ == "__main__":
    main()
