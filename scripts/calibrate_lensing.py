"""Find SNIa-Lensed inputs whose *kept* objects have chosen medians (PR #96, issue #92).

Lensed SNe are drawn before the trigger, and the trigger keeps magnified ones more often, so the
published medians of *found* lensed SNe cannot be used as inputs directly. This script reweights
one run made with wide inputs, and prints the inputs that give the targets after the trigger.

1. Copy the class file, and give its ``lensing`` section wide inputs (the defaults below):
   ``quad_fraction: 0.5``, ``mu_total: {median: 5.0, sigma_dex: 0.4, min: 1.0}``,
   ``double_delay: {median: 25.0, sigma_dex: 0.5}`` (``quad_delay`` as in the class).
2. Run it with the trigger and surveys you will use, for example ``elynx generate -c
   configs/runs/training.yaml --surveys rubin,ztf --class SNIa-Lensed --n 3000``.
3. ``python scripts/calibrate_lensing.py <run folder>`` prints the inputs.
4. Put them in the class file, run again, and check the kept medians (the script's ``--check``).

The magnification floor (``min: 2``) is left out of the reweighting; the check run includes it.
"""

from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


def load(run: str) -> pd.DataFrame:
    files = glob.glob(f"{run}/*/parquet/*HEAD.parquet")
    if not files:
        raise SystemExit(f"no HEAD Parquet files under {run}")
    return pd.concat(pd.read_parquet(f) for f in files)


def log_pdf(x: np.ndarray, median: float, sigma_dex: float) -> np.ndarray:
    return norm.pdf(np.log10(x), np.log10(median), sigma_dex)


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="output folder of the run")
    ap.add_argument("--check", action="store_true", help="only print the kept medians")
    ap.add_argument(
        "--run-inputs",
        nargs=5,
        type=float,
        default=[0.5, 5.0, 0.4, 25.0, 0.5],
        metavar=("QUAD", "MU", "MU_DEX", "DT", "DT_DEX"),
        help="the wide inputs of the run (default: 0.5 5.0 0.4 25.0 0.5)",
    )
    ap.add_argument(
        "--targets",
        nargs=3,
        type=float,
        default=[0.3, 6.0, 25.0],
        metavar=("QUAD", "MU", "DTMAX"),
        help="kept quad fraction, median magnification, median longest delay",
    )
    ap.add_argument(
        "--widths",
        nargs=2,
        type=float,
        default=[0.25, 0.4],
        metavar=("MU_DEX", "DT_DEX"),
        help="widths of the new inputs",
    )
    a = ap.parse_args()

    h = load(a.run)
    quad = h["SIM_lens_nimg"].to_numpy() == 4
    mu = h["SIM_lens_mu_tot"].to_numpy(float)
    dt2 = np.where(quad, 1.0, h["SIM_lens_dt2"].to_numpy(float))
    dtmax = h["SIM_lens_dt_max"].to_numpy(float)
    print(
        f"kept {len(h)}: quads {quad.mean():.3f}, median magnification {np.median(mu):.2f}, "
        f"median longest delay {np.median(dtmax):.1f} d"
    )
    if a.check:
        return
    q0, m0, s0, d0, sd0 = a.run_inputs
    tq, tm, td = a.targets
    s_mu, s_dt = a.widths

    def weights(p: np.ndarray) -> np.ndarray:
        p4, m_mu, m_dt = p
        w = np.where(quad, p4 / q0, (1 - p4) / (1 - q0))
        w = w * log_pdf(mu, m_mu, s_mu) / log_pdf(mu, m0, s0)
        return w * np.where(quad, 1.0, log_pdf(dt2, m_dt, s_dt) / log_pdf(dt2, d0, sd0))

    def stats(p: np.ndarray) -> tuple[float, float, float, float]:
        w = weights(p)
        return (
            w[quad].sum() / w.sum(),
            wmedian(mu, w),
            wmedian(dtmax, w),
            w.sum() ** 2 / (w**2).sum(),
        )

    def loss(p: np.ndarray) -> float:
        if not (0.01 < p[0] < 0.95 and p[1] > 0.5 and p[2] > 1):
            return 1e9
        q, m, d, _ = stats(p)
        return ((q - tq) / 0.01) ** 2 + (np.log(m / tm) / 0.01) ** 2 + (np.log(d / td) / 0.01) ** 2

    best = minimize(
        loss,
        [tq, tm * 0.8, td * 1.3],
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 2000},
    )
    q, m, d, neff = stats(best.x)
    print(
        f"inputs: quad_fraction {best.x[0]:.3f}, mu_total median {best.x[1]:.2f} "
        f"(sigma_dex {s_mu}), double_delay median {best.x[2]:.1f} (sigma_dex {s_dt})"
    )
    print(
        f"expected kept: quads {q:.3f}, median magnification {m:.2f}, "
        f"median longest delay {d:.1f} d (effective sample {neff:.0f}; "
        "a small one means the run's inputs were too narrow)"
    )


if __name__ == "__main__":
    main()
