"""Light-curve features for the benchmarks: the same numbers from elynx and ELAsTiCC objects.

One survey (LSST by default, as ELAsTiCC is LSST-only), fluxes in FLUXCAL, times in observer days
relative to the object's first detection (PHOTFLAG bit 4096), so different MJD ranges do not
matter.

Per band ``b`` (``u g r i z y``):

==================  ============================================================================
``npts_b``          points
``ndet_b``          detections
``peak_b``          log10 of the highest FLUXCAL (NaN if not positive)
``tpeak_b``         time of that point
``rise_b``          days from half the peak (before it, linearly interpolated) to the peak
``decline_b``       days from the peak to half the peak after it
``snr_b``           highest FLUXCAL / FLUXCALERR
==================  ============================================================================

Across bands: ``ndet``, ``duration`` (last minus first detection), the cadence as ``samenight``
(share of gaps between consecutive points shorter than 0.5 d) and ``gap_night`` (median days
between consecutive nights with points), ``tpeak`` (time of the brightest
point in any band) and colours at that time, ``g_r``, ``r_i``, ``i_z`` (magnitudes, from fluxes
interpolated linearly in each band; NaN where a flux is not positive). Missing values are NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = ("u", "g", "r", "i", "z", "y")
COLOURS = (("g", "r"), ("r", "i"), ("i", "z"))
DETECT = 4096


def _half_times(t: np.ndarray, f: np.ndarray, k: int) -> tuple[float, float]:
    """Days from half peak to the peak (before) and from the peak to half peak (after)."""
    half = f[k] / 2.0
    rise = decline = np.nan
    below = np.nonzero(f[:k] < half)[0]
    if len(below):
        j = below[-1]  # last point below half before the peak; interpolate to the next one
        t_half = t[j] + (half - f[j]) * (t[j + 1] - t[j]) / (f[j + 1] - f[j])
        rise = t[k] - t_half
    after = np.nonzero(f[k + 1 :] < half)[0]
    if len(after):
        j = k + 1 + after[0]
        t_half = t[j - 1] + (f[j - 1] - half) * (t[j] - t[j - 1]) / (f[j - 1] - f[j])
        decline = t_half - t[k]
    return rise, decline


def object_features(
    mjd: np.ndarray,
    band: np.ndarray,
    flux: np.ndarray,
    err: np.ndarray,
    flag: np.ndarray,
    max_days: float | None = None,
    bands: tuple[str, ...] = BANDS,
) -> dict[str, float]:
    """Features of one object (one survey's points).

    Parameters
    ----------
    mjd, band, flux, err, flag : ndarray
        MJD, band name, FLUXCAL, FLUXCALERR and PHOTFLAG of each point.
    max_days : float, optional
        Use only points up to this many days after the first detection (what an alert broker
        has seen by then). Default: all points.
    bands : tuple of str, default ``u g r i z y``
        The bands to describe (any survey's band names).

    Returns
    -------
    dict
        Feature name -> value (see the module docstring).
    """
    out: dict[str, float] = {}
    det = (flag.astype(np.int64) & DETECT) != 0
    t0 = mjd[det].min() if det.any() else (mjd.min() if len(mjd) else np.nan)
    if max_days is not None and np.isfinite(t0):
        keep = mjd - t0 <= max_days
        mjd, band, flux, err, flag, det = (x[keep] for x in (mjd, band, flux, err, flag, det))
    t = mjd - t0
    out["t_first"] = float(t0)  # MJD of the first detection (a reference time, not a feature)
    out["ndet"] = float(det.sum())
    out["duration"] = float(t[det].max() - t[det].min()) if det.any() else np.nan
    gaps = np.diff(np.sort(t))
    out["samenight"] = float((gaps < 0.5).mean()) if len(gaps) else np.nan
    # nights from the observer's clock (MJD, not t: t starts at a detection, mid-night)
    nights = np.diff(np.unique(np.floor(mjd)))
    out["gap_night"] = float(np.median(nights)) if len(nights) else np.nan
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    best_f, best_t = -np.inf, np.nan
    for b in bands:
        m = band == b
        out[f"npts_{b}"] = float(m.sum())
        out[f"ndet_{b}"] = float((m & det).sum())
        for name in ("peak", "tpeak", "rise", "decline", "snr"):
            out[f"{name}_{b}"] = np.nan
        if not m.any():
            continue
        o = np.argsort(t[m], kind="stable")
        tb, fb, eb = t[m][o], flux[m][o], err[m][o]
        series[b] = (tb, fb)
        k = int(np.argmax(fb))
        out[f"peak_{b}"] = float(np.log10(fb[k])) if fb[k] > 0 else np.nan
        out[f"tpeak_{b}"] = float(tb[k])
        out[f"snr_{b}"] = float(fb[k] / eb[k]) if eb[k] > 0 else np.nan
        if fb[k] > 0:
            out[f"rise_{b}"], out[f"decline_{b}"] = _half_times(tb, fb, k)
        if fb[k] > best_f:
            best_f, best_t = fb[k], tb[k]
    out["tpeak"] = float(best_t)
    for a, b in COLOURS:
        out[f"{a}_{b}"] = np.nan
        if a in series and b in series and np.isfinite(best_t):
            fa = np.interp(best_t, *series[a])
            fb_ = np.interp(best_t, *series[b])
            if fa > 0 and fb_ > 0:
                out[f"{a}_{b}"] = float(-2.5 * np.log10(fa / fb_))
    return out


def features(
    phot: pd.DataFrame, survey: str | None = "LSST", max_days: float | None = None
) -> pd.DataFrame:
    """Features of every object in a PHOT table.

    Parameters
    ----------
    phot : DataFrame
        Columns ``SNID``, ``MJD``, ``BAND``, ``FLUXCAL``, ``FLUXCALERR``, ``PHOTFLAG`` (and
        ``SURVEY`` if ``survey`` is given).
    survey : str or None, default "LSST"
        Keep only this survey's points; None keeps all.
    max_days : float, optional
        Use only points up to this many days after each object's first detection.

    Returns
    -------
    DataFrame
        One row per SNID (index ``SNID``), columns as in the module docstring.
    """
    if survey is not None and "SURVEY" in phot.columns:
        phot = phot[phot["SURVEY"] == survey]
    snid = phot["SNID"].to_numpy()
    order = np.argsort(snid, kind="stable")
    snid = snid[order]
    cols = {
        c: phot[c].to_numpy()[order] for c in ("MJD", "BAND", "FLUXCAL", "FLUXCALERR", "PHOTFLAG")
    }
    cols["BAND"] = cols["BAND"].astype(str)
    starts = np.r_[0, np.nonzero(snid[1:] != snid[:-1])[0] + 1] if len(snid) else np.array([], int)
    ends = np.r_[starts[1:], len(snid)]
    rows = []
    for a, b in zip(starts, ends, strict=True):
        rows.append(
            object_features(
                cols["MJD"][a:b].astype(float),
                cols["BAND"][a:b],
                cols["FLUXCAL"][a:b].astype(float),
                cols["FLUXCALERR"][a:b].astype(float),
                cols["PHOTFLAG"][a:b],
                max_days=max_days,
            )
        )
    return pd.DataFrame(rows, index=pd.Index(snid[starts], name="SNID"))
