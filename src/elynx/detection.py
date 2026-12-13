"""Detection efficiency against S/N (issue #38).

Without a ``detection`` section a survey detects every point with S/N >= ``snr_detect`` (the hard
cut elynx always used). With one, each point is detected with probability eff(band, S/N), read
from a SNANA ``SEARCHEFF_PIPELINE`` file, as ELAsTiCC and PLAsTiCC did:

.. code-block:: yaml

    detection:
      efficiency: plasticc_searcheff/LSST_SEARCHEFF_PIPELINE.DAT.gz   # relative to the data folder
      band_map: {y: Y}   # elynx band -> band in the file (unlisted bands keep their name)

Only positive S/N can give a detection (user decision, PR #75); the file's efficiency is used
between its tabulated S/N values (linear interpolation), 0 below the first and the last value
above the last. The detection draws have their own random numbers; noiseless fluxes don't change,
but noisy fluxes of later objects in a batch can (the batch shares one random stream, and a moved
trigger changes the follow-up and spec-z draws).
"""

from __future__ import annotations

import gzip
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class DetectionEfficiency:
    """Detection probability per band as a function of S/N.

    Attributes
    ----------
    source : str
        The efficiency file (as given in the survey configuration).
    curves : dict
        Band in the file -> (S/N values, efficiencies), both sorted by S/N.
    band_map : dict
        elynx band -> band in the file.
    """

    source: str
    curves: dict
    band_map: dict = field(default_factory=dict)

    @classmethod
    def from_cfg(cls, cfg: dict | None, data_dir: Path) -> DetectionEfficiency | None:
        """Build from a survey's ``detection`` section (None if absent or without a file).

        Parameters
        ----------
        cfg : dict or None
            The ``detection`` section.
        data_dir : pathlib.Path
            elynx's data folder; relative ``efficiency`` paths are read from there.

        Returns
        -------
        DetectionEfficiency or None
        """
        if not cfg or not cfg.get("efficiency"):
            return None
        path = Path(cfg["efficiency"])
        if not path.is_absolute():
            path = data_dir / path
        if not path.exists():
            raise FileNotFoundError(
                f"Detection efficiency file {path} not found (see scripts/fetch_sndata_root.py "
                "and scripts/fetch_plasticc_searcheff.py)"
            )
        return cls(str(cfg["efficiency"]), read_searcheff(path), dict(cfg.get("band_map", {})))

    def probability(self, bands: np.ndarray, snr: np.ndarray) -> np.ndarray:
        """Detection probability of each point.

        Parameters
        ----------
        bands : numpy.ndarray of str
            elynx band of each point.
        snr : numpy.ndarray
            S/N of each point.

        Returns
        -------
        numpy.ndarray
            Probabilities in [0, 1]; 0 for S/N <= 0 and for NaN.
        """
        snr = np.asarray(snr, float)
        bands = np.asarray(bands).astype(str)
        p = np.zeros(len(snr))
        for b in np.unique(bands):
            key = self.band_map.get(b, b)
            if key not in self.curves:
                raise KeyError(
                    f"Band {b!r} (file band {key!r}) has no curve in {self.source}; "
                    f"add it to detection.band_map (file bands: {sorted(self.curves)})"
                )
            x, y = self.curves[key]
            m = bands == b
            p[m] = np.interp(snr[m], x, y, left=0.0, right=y[-1])
        p = np.where(np.isfinite(snr) & (snr > 0), p, 0.0)
        return np.clip(p, 0.0, 1.0)


def read_searcheff(path: Path) -> dict:
    """Read a SNANA SEARCHEFF_PIPELINE file (plain or gzipped).

    Rows ``FILTER: <bands>`` start a curve for each listed band (e.g. ``FILTER: g`` or
    ``FILTER: gr``); following ``SNR:`` or ``ABS(SNR):`` rows give S/N and efficiency. The
    ``DOCUMENTATION`` block and comments are skipped.

    Parameters
    ----------
    path : pathlib.Path

    Returns
    -------
    dict
        Band -> (S/N values, efficiencies), sorted by S/N.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    curves: dict = {}
    current: list[str] = []
    in_doc = False
    with opener(path, "rt") as fh:
        for raw in fh:
            line = raw.split("#")[0].strip()
            if not line:
                continue
            if line.startswith("DOCUMENTATION:"):
                in_doc = True
            if in_doc:
                in_doc = not line.startswith("DOCUMENTATION_END")
                continue
            key, _, rest = line.partition(":")
            key = key.strip().upper()
            if key == "FILTER":
                current = list(rest.split()[0]) if rest.split() else []
                for b in current:
                    curves[b] = []
            elif key in ("SNR", "ABS(SNR)") and current:
                t = rest.split()
                for b in current:
                    curves[b].append((float(t[0]), float(t[1])))
    out = {}
    for b, rows in curves.items():
        a = np.array(sorted(rows))
        out[b] = (a[:, 0], a[:, 1])
    return out


def detection_rng(*key: int | str) -> np.random.Generator:
    """Random numbers for the detection draws only (not taken from the object's own stream).

    Parameters
    ----------
    *key : int or str
        Anything that identifies the object and survey (strings are hashed with CRC32).

    Returns
    -------
    numpy.random.Generator
    """
    parts = [zlib.crc32(k.encode()) if isinstance(k, str) else int(k) for k in key]
    return np.random.default_rng(np.random.SeedSequence([zlib.crc32(b"detect"), *parts]))
