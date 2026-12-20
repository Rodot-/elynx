#!/usr/bin/env python
"""Fetch SNANA's public data folder (SNDATA_ROOT) from Zenodo and unpack the parts elynx uses.

Zenodo record 23934400 (CC-BY-4.0), one file of about 2.6 GB, saved to
$ELYNX_DATA_DIR/sndata_root/. Only these folders are unpacked, into sndata_root/extracted/:

- models/searcheff: detection efficiency vs. S/N (DES, PS1 Pantheon, Roman, ...) and
  spectroscopic / host-redshift efficiencies (issues #37, #38);
- models/lensing: weak-lensing magnification maps (issue #31);
- spectrograph_tables: S/N tables of spectrographs (4MOST for TiDES spectra, issue #37).

One request; an existing download is reused (use --force to fetch again).

Usage
-----
    python scripts/fetch_sndata_root.py [--force]
"""

import argparse
import os
import tarfile
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/23934400/files/SNDATA_ROOT_2026-11-03.tar.gz/content"
NAME = "SNDATA_ROOT_2026-11-03.tar.gz"
PARTS = ("models/searcheff/", "models/lensing/", "spectrograph_tables/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="download again even if present")
    a = ap.parse_args()
    out = Path(os.environ.get("ELYNX_DATA_DIR", "data")) / "sndata_root"
    out.mkdir(parents=True, exist_ok=True)
    tgz = out / NAME
    if a.force or not tgz.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": "elynx"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tgz, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        print("fetched:", tgz)
    dest = out / "extracted"
    with tarfile.open(tgz) as t:
        members = [
            m
            for m in t.getmembers()
            if m.name.startswith(PARTS)
            and (m.isfile() or m.isdir())
            and ".." not in Path(m.name).parts
        ]
        t.extractall(dest, members=members, filter="data")
    print(f"unpacked {len(members)} entries into {dest}")


if __name__ == "__main__":
    main()
