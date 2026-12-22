"""Download the G-type star spectrum used to calibrate per-visit atmospheres (issue #57).

The Sun's spectrum from CALSPEC (STScI's flux standards; Bohlin et al. 2014): ``sun_mod_001``,
a model that covers the ultraviolet to the far infrared (made-up ground bands go to 5.6 micron).
Photometric calibration usually uses G stars like the Sun.

Writes ``<data>/stars/sun_mod_001.fits`` (1.2 MB). Run once per machine::

    python scripts/fetch_star_spectrum.py [--data DIR]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URL = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/sun_mod_001.fits"


def main() -> None:
    from elynx import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA_DIR, help="elynx data folder")
    args = ap.parse_args()
    out = args.data / "stars" / "sun_mod_001.fits"
    if out.exists():
        print(f"{out} already there")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "elynx-data-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if not data.startswith(b"SIMPLE"):
        raise RuntimeError(f"{URL} did not return a FITS file")
    tmp = out.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(out)
    print(f"wrote {out} ({len(data) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
