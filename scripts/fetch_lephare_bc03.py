#!/usr/bin/env python
"""Politely fetch what's needed to rebuild COSMOS2020's LePhare BC03 best fits (issue #115).

Two parts, both resumable:

1. **Templates** from the LePhare data repository (lephare-photoz/lephare-data, pinned to one
   commit): the 12 BC03 templates and ages that COSMOS2020 used for stellar masses (Weaver et al.
   2022, Sec. 6: "the same configuration as COSMOS2015", Laigle et al. 2016, Sec. 4.6; the
   repository's README lists ``BC03COMB_MOD.list`` and ``AGE_BC03COMB.dat`` for them), and the two
   dust laws (Calzetti et al. 2000 and the lambda^-0.9 curve of Arnouts et al. 2013). Saved in
   ``$ELYNX_DATA_DIR/lephare/``.
2. **Best-fit values per galaxy** from IRSA's COSMOS2020 Classic table, for the same galaxies as
   the host library (same cuts, same RA stripes): ``lp_model``, ``lp_age``, ``lp_dust``,
   ``lp_attenuation`` and LePhare's rest-frame absolute magnitudes (used as the check). Saved in
   ``$ELYNX_DATA_DIR/hosts/cosmos2020_lephare.parquet``, one row per ``id``.
"""

import argparse
import io
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_cosmos2020_hosts import HIGHZ_WHERE, TAP_URL, WHERE, data_dir  # noqa: E402

COMMIT = "4d3cdbce85a4fac163aa690c69b710cd10f09fd0"  # lephare-data, 2026-12-26
RAW = f"https://raw.githubusercontent.com/lephare-photoz/lephare-data/{COMMIT}/"
AGENT = {"User-Agent": "elynx-research-sim"}
FILES = [
    "sed/GAL/BC03_CHAB/BC03COMB_MOD.list",
    "sed/GAL/BC03_CHAB/AGE_BC03COMB.dat",
    "sed/GAL/BC03_CHAB/README",
    "sed/GAL/BC03_CHAB_DELAYED/README",
    "ext/SB_calzetti.dat",
    "ext/extlaw_0.9.dat",
    "ext/README.extinc",
]
LP_COLS = (
    "id, lp_zpdf, lp_model, lp_age, lp_dust, lp_attenuation, lp_mass_med, lp_mass_best, "
    "lp_chi2_best, lp_mfuv, lp_mnuv, lp_mu, lp_mg, lp_mr, lp_mi, lp_mz, lp_my, lp_mj, lp_mh, lp_mk"
)


def get(url: str, retries: int = 4, timeout: int = 1200, data: bytes | None = None) -> bytes:
    """Download one URL (GET, or POST with ``data``), retrying with growing pauses.

    Parameters
    ----------
    url : str
    retries : int
    timeout : int
        Seconds per attempt.
    data : bytes, optional
        Form data to POST.

    Returns
    -------
    bytes
    """
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=AGENT)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as err:  # noqa: BLE001
            print(f"  attempt {attempt + 1} failed: {err}", flush=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def template_files(out: Path) -> list[str]:
    """The repository paths of the 12 templates named in ``BC03COMB_MOD.list``.

    Parameters
    ----------
    out : Path
        Folder holding the downloaded list.

    Returns
    -------
    list of str
    """
    names = []
    for line in (out / "BC03COMB_MOD.list").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            names.append("sed/GAL/" + line.split()[0])
    return names


def fetch_templates(out: Path, pause: float) -> None:
    """Download the list, ages, dust laws and the 12 templates (skipping files already there).

    Parameters
    ----------
    out : Path
    pause : float
        Seconds between requests.
    """
    out.mkdir(parents=True, exist_ok=True)
    for path in FILES:
        name = path.replace("sed/GAL/", "").replace("/", "__") if path.endswith("README") else None
        f = out / (name or Path(path).name)
        if not f.exists():
            f.write_bytes(get(RAW + path))
            time.sleep(pause)
    for path in template_files(out):
        f = out / Path(path).name
        if not f.exists():
            t = time.time()
            f.write_bytes(get(RAW + path))
            mb = f.stat().st_size / 1e6
            print(f"{f.name}: {mb:.1f} MB ({time.time() - t:.0f}s)", flush=True)
            time.sleep(pause)
    (out / "SOURCE.txt").write_text(
        f"Downloaded from https://github.com/lephare-photoz/lephare-data at commit {COMMIT}.\n"
        "BC03 templates (Bruzual & Charlot 2003, Chabrier IMF) and the COSMOS2020 list/ages; "
        "dust laws SB_calzetti.dat (Calzetti et al. 2000) and extlaw_0.9.dat (Arnouts et al. "
        "2013). Fetched by scripts/fetch_lephare_bc03.py (elynx issue #115).\n"
    )


def tap(where: str) -> pd.DataFrame:
    """One IRSA TAP query of the LePhare columns.

    Parameters
    ----------
    where : str
        ADQL condition.

    Returns
    -------
    DataFrame
    """
    q = f"SELECT {LP_COLS} FROM cosmos2020c WHERE " + where
    data = urllib.parse.urlencode({"QUERY": q, "FORMAT": "csv"}).encode()
    return pd.read_csv(io.BytesIO(get(TAP_URL, data=data)))


def fetch_fits(hosts: Path, imax: float, zmax: float, stripe: float, pause: float) -> None:
    """Fetch the per-galaxy LePhare values for the host library's galaxies, in RA stripes.

    Parameters
    ----------
    hosts : Path
        The data folder's ``hosts`` folder.
    imax, zmax, stripe : float
        As in ``fetch_cosmos2020_hosts.py`` (the defaults match the host library).
    pause : float
        Seconds between requests.
    """
    chunks = hosts / "cosmos2020_lephare_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    for ra0 in np.arange(149.3, 150.9, stripe):
        f = chunks / f"ra_{ra0:.2f}.csv"
        if f.exists():
            continue
        t = time.time()
        r0, r1 = round(ra0, 3), round(ra0 + stripe, 3)
        df = tap(WHERE.format(ra0=r0, ra1=r1, imax=imax))
        df.to_csv(f, index=False)
        print(f"RA {ra0:.2f}: {len(df)} galaxies ({time.time() - t:.0f}s)", flush=True)
        time.sleep(pause)
    f = chunks / f"highz_{zmax:g}.csv"
    if zmax > 4.6 and not f.exists():
        tap(HIGHZ_WHERE.format(zmax=zmax, imax=imax)).to_csv(f, index=False)
    files = sorted(chunks.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates("id").sort_values("id").reset_index(drop=True)
    df.to_parquet(hosts / "cosmos2020_lephare.parquet")
    print(f"Wrote {len(df)} galaxies to cosmos2020_lephare.parquet")


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--imax", type=float, default=27.0)
    p.add_argument("--zmax", type=float, default=10.0)
    p.add_argument("--stripe", type=float, default=0.1)
    p.add_argument("--pause", type=float, default=10.0)
    p.add_argument("--skip-fits", action="store_true", help="templates only")
    a = p.parse_args()
    fetch_templates(data_dir() / "lephare", min(a.pause, 2.0))
    if not a.skip_fits:
        fetch_fits(data_dir() / "hosts", a.imax, a.zmax, a.stripe, a.pause)


if __name__ == "__main__":
    main()
