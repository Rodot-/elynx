#!/usr/bin/env python
"""Fetch PLAsTiCC's search-efficiency files from Zenodo into $ELYNX_DATA_DIR/plasticc_searcheff.

From "Libraries & Recommended Citations for using PLAsTiCC Models" (Zenodo record 6672739,
CC-BY-4.0; Kessler et al. 2019): the LSST detection efficiency vs. S/N used by PLAsTiCC and
ELAsTiCC (copied from DES), the trigger logic, the spectroscopic efficiency and the 4MOST
host-redshift efficiency. Five files, about 3 kB. One request at a time; files already present
are skipped (use --force to fetch again).

Usage
-----
    python scripts/fetch_plasticc_searcheff.py [--force]
"""

import argparse
import os
import time
import urllib.request
from pathlib import Path

RECORD = "https://zenodo.org/api/records/6672739/files/{name}/content"
FILES = [
    "LSST_SEARCHEFF_PIPELINE.DAT.gz",
    "LSST_PIPELINE_LOGIC.DAT.gz",
    "LSST_SPECEFF_DES+0.2mag.TEXT.gz",
    "LSST+4MOST_zHOST_WFD.TEXT.gz",
    "LSST+4MOST_zHOST_DDF.TEXT.gz",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="fetch files that are already present")
    a = ap.parse_args()
    out = Path(os.environ.get("ELYNX_DATA_DIR", "data")) / "plasticc_searcheff"
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = out / name
        if dest.exists() and not a.force:
            print("present:", dest)
            continue
        req = urllib.request.Request(RECORD.format(name=name), headers={"User-Agent": "elynx"})
        with urllib.request.urlopen(req, timeout=60) as r:
            dest.write_bytes(r.read())
        print("fetched:", dest)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
