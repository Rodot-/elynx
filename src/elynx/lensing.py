"""Weak-lensing magnification from a SNANA probability map (issue #31).

With ``weak_lensing: {map: PLANCKCOSMO}`` in a run file, every object (except classes with their
own strong lensing) gets a magnitude shift ``SIM_LENSDMU`` = -2.5 log10(magnification) drawn
from the map's distribution at its redshift, as SNANA's ``WEAKLENS_PROBMAP_FILE``:

- ``PLANCKCOSMO`` (default): Shah et al. 2025 / Kainulainen et al. 2009, z 0.1 to 3.0;
- ``MICECAT``: ELAsTiCC's map (log-normal plus the MICECATv1 simulation), z 0.4 to 3.9;
- or a path to another map with the same three columns (z, deltaMU, probability).

Between the map's redshifts the shift is interpolated (same random number at both); below the
lowest redshift the shift at that redshift is scaled by z / z_min, as SNANA does; above the
highest the last redshift is used. The draws have their own random numbers, so turning lensing on
changes nothing else in an object.
"""

from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

MAPS = {
    "PLANCKCOSMO": "sndata_root/extracted/models/lensing/LENSING_PROBMAP_PLANCKCOSMO.DAT",
    "MICECAT": "sndata_root/extracted/models/lensing/LENSING_PROBMAP_LogNormal+MICECATv1.DAT",
}


@lru_cache(maxsize=4)
def read_probmap(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a SNANA lensing map.

    Parameters
    ----------
    path : str

    Returns
    -------
    zs : numpy.ndarray
        The map's redshifts, increasing.
    dmu : numpy.ndarray
        Magnitude-shift grid of each redshift, shape (len(zs), n).
    cdf : numpy.ndarray
        Cumulative probability on that grid, same shape, from 0 to 1.
    """
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != 3:
                continue
            try:
                rows.append((float(p[0]), float(p[1]), float(p[2])))
            except ValueError:
                continue
    a = np.array(rows)
    zs = np.unique(a[:, 0])
    grids, cdfs, n = [], [], None
    for z in zs:
        m = a[:, 0] == z
        if m.sum() < 10:  # stray rows (the MICECAT file has one)
            continue
        d, pr = a[m, 1], np.clip(a[m, 2], 0.0, None)
        o = np.argsort(d)
        d, pr = d[o], pr[o]
        c = np.cumsum(pr)
        if c[-1] <= 0:
            continue
        grids.append(d)
        cdfs.append(c / c[-1])
        n = len(d) if n is None else min(n, len(d))
    keep = [z for z in zs if (a[:, 0] == z).sum() >= 10]
    assert n is not None
    return (
        np.array(keep[: len(grids)], float),
        np.array([g[:n] for g in grids]),
        np.array([c[:n] for c in cdfs]),
    )


def _inverse(dmu: np.ndarray, cdf: np.ndarray, u: float) -> float:
    """The shift at cumulative probability ``u`` of one redshift's distribution."""
    c, k = np.unique(cdf, return_index=True)  # drop flat stretches
    return float(np.interp(u, c, dmu[k]))


class WeakLensing:
    """Draws weak-lensing magnitude shifts.

    Parameters
    ----------
    path : str or Path
        The probability map.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.zs, self.dmu, self.cdf = read_probmap(self.path)

    @classmethod
    def from_cfg(cls, cfg: dict | None, data_dir: Path) -> WeakLensing | None:
        """Build from a run file's ``weak_lensing`` section.

        Parameters
        ----------
        cfg : dict or None
            ``{map: PLANCKCOSMO | MICECAT | path}``; None or ``enabled: false`` turns it off.
        data_dir : Path
            ``ELYNX_DATA_DIR`` (the named maps live there).

        Returns
        -------
        WeakLensing or None
        """
        if not cfg or not cfg.get("enabled", True):
            return None
        name = str(cfg.get("map", "PLANCKCOSMO"))
        path = Path(data_dir) / MAPS[name] if name in MAPS else Path(name)
        if not path.exists():
            raise FileNotFoundError(
                f"weak-lensing map {path} not found; run scripts/fetch_sndata_root.py"
            )
        return cls(path)

    def shift(self, z: float, u: float) -> float:
        """Magnitude shift at redshift ``z`` for the uniform random number ``u``.

        Parameters
        ----------
        z : float
        u : float
            In [0, 1).

        Returns
        -------
        float
            -2.5 log10(magnification); positive means fainter.
        """
        zs = self.zs
        if z <= zs[0]:
            return _inverse(self.dmu[0], self.cdf[0], u) * max(z, 0.0) / zs[0]
        if z >= zs[-1]:
            return _inverse(self.dmu[-1], self.cdf[-1], u)
        k = int(np.searchsorted(zs, z)) - 1
        w = (z - zs[k]) / (zs[k + 1] - zs[k])
        lo = _inverse(self.dmu[k], self.cdf[k], u)
        hi = _inverse(self.dmu[k + 1], self.cdf[k + 1], u)
        return (1 - w) * lo + w * hi

    def draw(self, z: np.ndarray, seed: int) -> np.ndarray:
        """One shift per object, from the batch seed (own random numbers).

        Parameters
        ----------
        z : numpy.ndarray
            Cosmological redshifts.
        seed : int
            The batch seed.

        Returns
        -------
        numpy.ndarray
        """
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(b"lens")]))
        u = rng.random(len(z))
        return np.array([self.shift(float(zi), float(ui)) for zi, ui in zip(z, u, strict=True)])
