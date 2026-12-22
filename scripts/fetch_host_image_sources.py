"""Download the survey tiles that `elynx add-real-host-images` cuts host stamps from.

All hosts are COSMOS galaxies, so a few dozen large tiles per survey cover them. Files are
downloaded one at a time with a pause between them (no load on the servers), into
``$ELYNX_HOST_IMAGE_SOURCES`` (see ``elynx paths``). Running again skips finished files.

    python scripts/fetch_host_image_sources.py legacysurveys   # ~5 GB, 42 bricks, g r i z
    python scripts/fetch_host_image_sources.py panstarrs1      # ~10 GB, 16 skycells, g r i z y
    python scripts/fetch_host_image_sources.py sdss            # ~2 GB, 136 fields, u g r i z
    python scripts/fetch_host_image_sources.py ztf             # ~2.5 GB, 30 reference images
    python scripts/fetch_host_image_sources.py jwst            # ~59 GB, 20 COSMOS-Web tiles

The sky area defaults to the TRAIN_01-03 host footprint (COSMOS); ``--dataset`` uses the hosts
of a dataset's ``HOSTIMG`` instead. ``jwst`` always fetches the whole COSMOS-Web field (its 20
tiles), with a longer pause between its large files (about 400 MB each).
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import time
import urllib.parse
from pathlib import Path

import numpy as np

AGENT = "elynx-research-client"
PAUSE = 1.0  # seconds between files
BOX = (149.38, 150.80, 1.59, 2.83)  # ra_min, ra_max, dec_min, dec_max of the COSMOS hosts


def fetch(url: str, out: Path, check: bool = True) -> bool:
    """Download one file (skip it if done); True on success."""
    if out.exists() and out.stat().st_size > 0:
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    r = subprocess.run(
        [
            "curl",
            "-sS",
            "-f",
            "--retry",
            "5",
            "--retry-delay",
            "10",
            "-A",
            AGENT,
            "-o",
            str(part),
            url,
        ],
        check=False,
    )
    time.sleep(PAUSE)
    if r.returncode != 0:
        print(f"FAILED {url}")
        part.unlink(missing_ok=True)
        if check:
            raise SystemExit(1)
        return False
    part.rename(out)
    return True


def get_text(url: str) -> str:
    r = subprocess.run(["curl", "-sS", "-f", "-A", AGENT, url], capture_output=True, check=True)
    time.sleep(PAUSE)
    return r.stdout.decode()


def legacysurveys(root: Path, box: tuple) -> None:
    from astropy.table import Table

    d = root / "legacysurveys_dr10"
    base = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south"
    fetch(f"{base}/survey-bricks-dr10-south.fits.gz", d / "survey-bricks-dr10-south.fits.gz")
    t = Table.read(d / "survey-bricks-dr10-south.fits.gz")
    ra0, ra1, de0, de1 = box
    t = t[(t["ra2"] > ra0) & (t["ra1"] < ra1) & (t["dec2"] > de0) & (t["dec1"] < de1)]
    t.write(d / "bricks_cosmos.fits", overwrite=True)
    kinds = [f"{k}-{b}" for k in ("image", "invvar", "psfsize") for b in "griz"] + ["maskbits"]
    for i, b in enumerate(t["brickname"]):
        for k in kinds:
            n = f"legacysurvey-{b}-{k}.fits.fz"
            fetch(f"{base}/coadd/{b[:3]}/{b}/{n}", d / "coadd" / n, check=False)
        print(f"  {i + 1}/{len(t)} bricks")


def panstarrs1(root: Path, box: tuple) -> None:
    d = root / "panstarrs1_stacks"
    ra0, ra1, de0, de1 = box
    cells = set()
    for ra in np.arange(ra0 + 0.05, ra1 + 0.15, 0.3):
        for dec in np.arange(de0 + 0.05, de1 + 0.15, 0.3):
            q = f"ra={ra:.3f}&dec={dec:.3f}&filters=r&type=stack"
            txt = get_text(f"https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?{q}")
            for line in txt.splitlines()[1:]:
                f = line.split()
                cells.add((int(f[0]), int(f[1])))
    for i, (p, s) in enumerate(sorted(cells)):
        for b in "grizy":
            for x in ("unconv.fits", "unconv.wt.fits", "unconv.mask.fits"):
                n = f"rings.v3.skycell.{p}.{s:03d}.stk.{b}.{x}"
                url = f"https://ps1images.stsci.edu/rings.v3.skycell/{p}/{s:03d}/{n}"
                fetch(url, d / n, check=False)
        print(f"  {i + 1}/{len(cells)} skycells")


def sdss(root: Path, box: tuple) -> None:
    from astropy.table import Table

    d = root / "sdss_dr17"
    fetch(
        "https://data.sdss.org/sas/dr17/eboss/resolve/2013-07-29/window_flist.fits",
        d / "window_flist.fits",
    )
    t = Table.read(d / "window_flist.fits")
    ra0, ra1, de0, de1 = box
    m = (t["RA"] > ra0 - 0.15) & (t["RA"] < ra1 + 0.15)
    m &= (t["DEC"] > de0 - 0.15) & (t["DEC"] < de1 + 0.15)
    m &= np.array([str(r).strip().strip("b'") == "301" for r in t["RERUN"]])
    t = t[m]
    with open(d / "fields_cosmos.csv", "w") as fh:
        fh.write("run,rerun,camcol,field\n")
        for r in t:
            fh.write(f"{r['RUN']},301,{r['CAMCOL']},{r['FIELD']}\n")
    for i, r in enumerate(t):
        run, cc, fd = int(r["RUN"]), int(r["CAMCOL"]), int(r["FIELD"])
        for b in "ugriz":
            n = f"frame-{b}-{run:06d}-{cc}-{fd:04d}.fits.bz2"
            url = f"https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/{run}/{cc}/{n}"
            fetch(url, d / "frames" / n, check=False)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(t)} fields")


def ztf(root: Path, box: tuple) -> None:
    d = root / "ztf_ref"
    ra0, ra1, de0, de1 = box
    q = urllib.parse.urlencode(
        {
            "POS": f"{(ra0 + ra1) / 2:.3f},{(de0 + de1) / 2:.3f}",
            "SIZE": f"{ra1 - ra0 + 0.05:.2f},{de1 - de0 + 0.05:.2f}",
            "INTERSECT": "OVERLAPS",
            "ct": "csv",
            "columns": "field,ccdid,qid,filtercode,ra,dec,nframes,maglimit,infobits",
        }
    )
    txt = get_text(f"https://irsa.ipac.caltech.edu/ibe/search/ztf/products/ref?{q}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "quadrants_cosmos.csv").write_text(txt)
    rows = list(csv.DictReader(io.StringIO(txt)))
    for i, r in enumerate(rows):
        f, c, q_, fl = int(r["field"]), int(r["ccdid"]), int(r["qid"]), r["filtercode"]
        for x in ("refimg", "refunc"):
            n = f"ztf_{f:06d}_{fl}_c{c:02d}_q{q_}_{x}.fits"
            url = (
                f"https://irsa.ipac.caltech.edu/ibe/data/ztf/products/ref/{f // 1000:03d}/"
                f"field{f:06d}/{fl}/ccd{c:02d}/q{q_}/{n}"
            )
            fetch(url, d / "refs" / n, check=False)
        print(f"  {i + 1}/{len(rows)} reference images")


def jwst(root: Path, box: tuple) -> None:
    """COSMOS-Web DR1 NIRCam mosaics at 60 mas: science and error images (issue #25)."""
    d = root / "cosmosweb_dr1"
    base = "https://cosmos2025.iap.fr/data/nircam/extensions"
    names = [
        f"mosaic_nircam_{f}_COSMOS-Web_60mas_{t}{i}_v1.0_{kind}.fits.gz"
        for f in ("f115w", "f150w", "f277w", "f444w")
        for t in "AB"
        for i in range(1, 11)
        for kind in ("sci", "err")
    ]
    for k, n in enumerate(names):
        out = d / n
        if out.exists() and out.stat().st_size > 0:
            continue
        if fetch(f"{base}/{n}", out, check=False):
            # a cut-off download is still a file: check the gzip stream is complete
            if subprocess.run(["gzip", "-t", str(out)], capture_output=True).returncode != 0:
                print(f"BROKEN {n}: removed, run again to retry")
                out.unlink()
            time.sleep(10)  # large files: a longer pause
        print(f"  {k + 1}/{len(names)} files")


SOURCES = {
    "legacysurveys": legacysurveys,
    "panstarrs1": panstarrs1,
    "sdss": sdss,
    "ztf": ztf,
    "jwst": jwst,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--dataset", type=Path, help="Use the hosts of this dataset's HOSTIMG.")
    ap.add_argument("--out", type=Path, help="Default: ELYNX_HOST_IMAGE_SOURCES.")
    a = ap.parse_args()
    from elynx import HOST_IMAGE_SOURCES_DIR

    box = BOX
    if a.dataset:
        import pandas as pd

        h = pd.read_parquet(a.dataset / "HOSTIMG" / "hosts.parquet", columns=["ra", "dec"])
        box = (h.ra.min() - 0.01, h.ra.max() + 0.01, h.dec.min() - 0.01, h.dec.max() + 0.01)
    root = a.out or HOST_IMAGE_SOURCES_DIR
    print(f"{a.source}: sky box {np.round(box, 3).tolist()} -> {root}")
    SOURCES[a.source](root, box)
    print("done")


if __name__ == "__main__":
    main()
