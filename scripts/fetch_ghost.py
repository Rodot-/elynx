"""Download the GHOST host catalogue and the NASA-Sloan Atlas, for ``build_ghost_grids.py``.

Files go to ``$ELYNX_DATA_DIR/ghost/GHOST.csv`` (82 MB) and
``$ELYNX_DATA_DIR/nsa/nsa_v1_0_1.fits`` (2.5 GB). Only needed to rebuild
``src/elynx/ghost_grids.json``; simulations use the packaged grids.

Downloads are sequential, in 100 MB pieces that resume after a dropped connection (the SDSS
server often stalls on one long request), with pauses between retries.

Usage::

    python scripts/fetch_ghost.py            # both files
    python scripts/fetch_ghost.py --only nsa
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

from elynx import DATA_DIR

GHOST_URL = "https://www.dropbox.com/s/a0fufc3827pfril/GHOST.csv?dl=1"
NSA_URL = "https://data.sdss.org/sas/dr17/sdss/atlas/v1/nsa_v1_0_1.fits"
NSA_SIZE = 2_460_470_400
PIECE = 100 * 2**20
HEADERS = {"User-Agent": "elynx-download"}

README = {
    "ghost": (
        "# ghost\n- `GHOST.csv`: GHOST host catalogue (Gagliano et al. 2021), 16,228 "
        "transients with PS1 host photometry, from the link in the `astro_ghost` package "
        "({url}). Downloaded {date} by `scripts/fetch_ghost.py`. Used by "
        "`scripts/build_ghost_grids.py` (issue #67), which also writes "
        "`ghost_hosts_restframe.parquet` and `nsa_field_restframe.parquet` here.\n"
    ),
    "nsa": (
        "# nsa\n- `nsa_v1_0_1.fits`: NASA-Sloan Atlas v1.0.1 (Blanton et al. 2011), "
        "641,409 galaxies, from {url}. Downloaded {date} by `scripts/fetch_ghost.py`. "
        "The comparison sample for the GHOST host grids (issue #67).\n"
    ),
}


def _get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    """Fetch a URL, or a byte range of it.

    Parameters
    ----------
    url : str
        Address.
    start, end : int or None
        First and last byte (inclusive); None: the whole file.

    Returns
    -------
    bytes
        The content.
    """
    h = dict(HEADERS)
    if start is not None:
        h["Range"] = f"bytes={start}-{end}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=900) as r:
        return r.read()


def fetch_whole(url: str, out: Path, tries: int = 5) -> None:
    """Download a small file in one request, with retries.

    Parameters
    ----------
    url : str
        Address.
    out : pathlib.Path
        Destination; skipped if it exists.
    tries : int, default 5
        Attempts before giving up.

    Returns
    -------
    None
    """
    if out.exists():
        print(f"{out} exists")
        return
    for k in range(tries):
        try:
            data = _get(url)
            out.with_suffix(".part").write_bytes(data)
            out.with_suffix(".part").rename(out)
            print(f"{out}: {len(data):,} bytes")
            return
        except OSError as e:
            print(f"retry {k + 1}: {e}")
            time.sleep(30)
    raise SystemExit(f"failed: {url}")


def fetch_pieces(url: str, out: Path, size: int, tries: int = 5) -> None:
    """Download a large file in 100 MB ranges, appending to a ``.part`` file (resumable).

    Parameters
    ----------
    url : str
        Address.
    out : pathlib.Path
        Destination; skipped if it exists with the right size.
    size : int
        Expected size in bytes.
    tries : int, default 5
        Attempts per piece.

    Returns
    -------
    None
    """
    if out.exists() and out.stat().st_size == size:
        print(f"{out} exists")
        return
    part = out.with_suffix(".part")
    done = part.stat().st_size if part.exists() else 0
    with part.open("ab") as f:
        while done < size:
            end = min(done + PIECE, size) - 1
            for k in range(tries):
                try:
                    data = _get(url, done, end)
                    if len(data) != end - done + 1:
                        raise OSError(f"got {len(data)} bytes")
                    break
                except OSError as e:
                    print(f"retry {k + 1} at byte {done:,}: {e}")
                    time.sleep(30)
            else:
                raise SystemExit(f"failed at byte {done:,}; run again to resume")
            f.write(data)
            f.flush()
            done = end + 1
            print(f"{done / size:.0%}", flush=True)
            time.sleep(2)
    part.rename(out)


def main() -> None:
    """Download what ``--only`` asks for (default both).

    Returns
    -------
    None
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=["ghost", "nsa"])
    a = ap.parse_args()
    date = time.strftime("%Y-%m-%d")
    for name, url in (("ghost", GHOST_URL), ("nsa", NSA_URL)):
        if a.only and a.only != name:
            continue
        d = DATA_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        if name == "ghost":
            fetch_whole(url, d / "GHOST.csv")
        else:
            fetch_pieces(url, d / "nsa_v1_0_1.fits", NSA_SIZE)
        if not (d / "README.md").exists():
            (d / "README.md").write_text(README[name].format(url=url, date=date))


if __name__ == "__main__":
    main()
