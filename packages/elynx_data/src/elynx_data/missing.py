"""Which values mean "missing" in each column of an elynx dataset.

elynx writes three kinds of filler (measured on TRAIN_03_dev, and set where the code writes them):

- NaN or empty: a value that doesn't apply (a kilonova parameter on a supernova). Always missing.
- -999: host values when there is no host or a value couldn't be found (``hosts.py``,
  ``hostsed.py``): position, separation, magnitudes and their errors, mass, SFR, the host-spectrum
  weights.
- -9: no spectroscopic redshift (``HOSTGAL_SPECZ*``), no photo-z for a hostless object, and the
  4MOST spectrum columns of an object without a spectrum (``SPEC_*``, ``SIM_SPEC_*``;
  ``spectra.py``).

The fillers are given per column pattern, not for every column: -9 or -1 can be real values
elsewhere (``SIM_LOGXLAN`` reaches -9, ``SIM_LOGMASS`` reaches -1). A real-data import can add its
own rules with :func:`add_rule`.
"""

from __future__ import annotations

import fnmatch

import numpy as np

# (column pattern, filler values); the first matching pattern wins
RULES: list[tuple[str, tuple[float, ...]]] = [
    ("HOSTGAL*_SPECZ*", (-9.0,)),
    ("HOSTGAL*_PHOTOZ*", (-9.0, -999.0)),  # -9 for hostless objects (hosts.py)
    ("SPEC_*", (-9.0,)),
    ("SIM_SPEC_*", (-9.0,)),
    ("HOSTGAL*", (-999.0,)),  # every host column, RA and Dec too, when there is no host
    ("SIM_HOST_*", (-999.0,)),
    ("SIM_HOSTSED_*", (-999.0,)),
]


def add_rule(pattern: str, fillers: tuple[float, ...] | list[float], first: bool = True) -> None:
    """Add a rule (``fnmatch`` pattern, filler values), checked before the others by default."""
    rule = (pattern, tuple(float(f) for f in fillers))
    RULES.insert(0, rule) if first else RULES.append(rule)


def fillers(column: str) -> tuple[float, ...]:
    """The filler values that mean "missing" in this column (besides NaN and empty)."""
    for pattern, values in RULES:
        if fnmatch.fnmatchcase(column, pattern):
            return values
    return ()


def is_missing(column: str, values: np.ndarray) -> np.ndarray:
    """True where a value of ``column`` is missing: NaN, None, empty text or one of its fillers."""
    v = np.asarray(values)
    if v.dtype.kind in "OUS":
        s = v.astype(str)
        out = np.isin(np.char.strip(s), ["", "nan", "None", "NULL"])
        if v.dtype.kind == "O":
            out |= np.array([x is None for x in v], bool)
        return out
    x = v.astype(float)
    out = ~np.isfinite(x)
    f = fillers(column)
    if f:
        out |= np.isin(x, f)
    return out
