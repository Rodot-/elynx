#!/usr/bin/env python
"""Convert POSSIS kilonova model files (Bulla 2019 / Dhawan et al. 2019 grid) to an SNANA SIMSED
library.

Input files ``nph<X>_mej<Y>_phi<Z>_T<W>.txt`` contain, for each of Nobs viewing angles
(equally spaced in cos(theta), edge-on to face-on), Nwave wavelengths and Ntime time bins,
the flux F_lambda at 10 pc [erg/s/cm^2/A].  Each (file, viewing angle) becomes one SIMSED
template (phase, wavelength, flux) with parameters MEJ, PHI, T0, COSTHETA.

Usage:
    python scripts/convert_possis.py data/sed_models/possis/2019_bulla
    data/sed_models/possis/SIMSED.KN-B19-POSSIS
"""

import gzip
import re
import sys
from pathlib import Path

import numpy as np


def read_possis(path: Path):
    with open(path) as fh:
        nobs = int(fh.readline())
        nwave = int(fh.readline())
        ntime, ti, tf = fh.readline().split()
    ntime, ti, tf = int(ntime), float(ti), float(tf)
    data = np.loadtxt(path, skiprows=3)
    step = (tf - ti) / ntime
    phases = ti + step * (np.arange(ntime) + 0.5)  # bin centres (as in make_lcs.py)
    blocks = []
    for k in range(nobs):
        blk = data[k * nwave : (k + 1) * nwave]
        blocks.append((blk[:, 0], blk[:, 1:]))  # wave [nwave], flux [nwave, ntime]
    cos = np.linspace(0, 1, nobs)
    return phases, blocks, cos


def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    lines = []
    idx = 0
    pat = re.compile(r"mej([0-9.]+)_phi([0-9.]+)_T([0-9.e+]+)\.txt")
    for f in sorted(src.glob("nph*_mej*_phi*_T*.txt")):
        m = pat.search(f.name)
        mej, phi, t0 = float(m.group(1)), float(m.group(2)), float(m.group(3))
        phases, blocks, cos = read_possis(f)
        for k, (wave, flux) in enumerate(blocks):
            idx += 1
            name = f"{f.stem}_cos{cos[k]:.2f}.SED"
            with gzip.open(dst / (name + ".gz"), "wt") as out:
                for it, ph in enumerate(phases):
                    for iw, w in enumerate(wave):
                        out.write(f"{ph:.4f} {w:.2f} {flux[iw, it]:.5e}\n")
            lines.append(f"SED: {name}  {idx:5d}  {mej:.3f}  {phi:.1f}  {t0:.1f}  {cos[k]:.3f}")
    header = [
        "# POSSIS kilonova models (Bulla 2019, MNRAS 489, 5037; Dhawan et al. 2019) "
        "converted by elynx",
        "# Flux is F_lambda at 10 pc [erg/s/cm^2/A]; viewing angles equally spaced in cos(theta).",
        "MODEL: KN-B19-POSSIS",
        "FLUX_SCALE: 1.0",
        f"RESTLAMBDA_RANGE: {wave.min():.0f} {wave.max():.0f}",
        "NPAR: 5",
        "PARNAMES: KN_INDEX MEJ PHI T0 COSTHETA",
        "",
    ]
    (dst / "SED.INFO").write_text("\n".join(header + lines) + "\n")
    print(f"wrote {idx} templates to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
