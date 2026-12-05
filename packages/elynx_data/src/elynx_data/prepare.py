"""Prepare: the settings that turn one object's observations into model inputs.

Nothing is assumed: the user lists which point columns and which object columns the model
sees. Columns that reveal the true answer are refused unless ``allow_truth=True``.

Point columns (one value per observation; names on the left)::

    time       days since the anchor (always included)
    flux       FLUXCAL            flux_err   FLUXCALERR
    band       index into the export's band table (survey + filter)
    detected   S/N >= 5 (PHOTFLAG bit 4096)       saturated  PHOTFLAG bit 1024
    psf_sig    PSF_SIG1           sky_sig    SKY_SIG        zeropt   ZEROPT
    exptime    EXPTIME [s]. Datasets made before elynx 0.3.0 have none: the survey
               card's typical value for the band is used instead, and exptime_mask
               is False for those points.
    psf_fwhm   PSF full width at half maximum [arcsec]
               (from PSF_SIG1 and the card's pixel scale)
    sky_noise  sky noise [nJy in 1 square arcsec]
               (from SKY_SIG, ZEROPT and the card's pixel scale)
    njy_per_e  flux [nJy] of one electron (from ZEROPT)
               These three are in the same units for every survey; psf_sig, sky_sig
               and zeropt are not.
    true_flux  SIM_FLUXCAL_TRUE   (truth: needs allow_truth)

Band features (``band_features``): facts about each band from the survey cards (see
``elynx_data.surveycard``), stored once per band, not per point. Set ``cards`` to add or
replace cards ({survey label: YAML path}).

Object column groups (or single HEAD column names)::

    host_mags, host_mag_errs, host_properties, host_position, position, mwebv, photoz, specz

Missing values (NaN, or the elynx markers -9, -99, -999) get a mask.
"""

from __future__ import annotations

import dataclasses
import zlib
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from elynx_data.classmap import ClassMap

PHOTFLAG_DETECT, PHOTFLAG_SATURATED = 4096, 1024
MISSING_MARKERS = (-9.0, -99.0, -999.0)

POINT_SOURCES = {
    "flux": "FLUXCAL",
    "flux_err": "FLUXCALERR",
    "psf_sig": "PSF_SIG1",
    "sky_sig": "SKY_SIG",
    "zeropt": "ZEROPT",
    "exptime": "EXPTIME",
    "true_flux": "SIM_FLUXCAL_TRUE",
}
POINT_COLUMNS = [
    "time",
    "flux",
    "flux_err",
    "band",
    "detected",
    "saturated",
    "psf_sig",
    "sky_sig",
    "zeropt",
    "exptime",
    "psf_fwhm",
    "sky_noise",
    "njy_per_e",
    "true_flux",
]
CONVERTED = {"psf_fwhm": ["PSF_SIG1"], "sky_noise": ["SKY_SIG", "ZEROPT"], "njy_per_e": ["ZEROPT"]}
# can be missing: stored with <name>_mask
MASKED_POINT_COLUMNS = (
    "exptime",
    "psf_fwhm",
    "sky_noise",
)
TRUTH_POINT_COLUMNS = {"true_flux"}

OBJECT_GROUPS = {
    "host_mags": [f"HOSTGAL_MAG_{b}" for b in "ugrizY"],
    "host_mag_errs": [f"HOSTGAL_MAGERR_{b}" for b in "ugrizY"],
    "host_properties": ["HOSTGAL_LOGMASS", "HOSTGAL_LOGSFR"],
    "host_position": ["HOSTGAL_SNSEP", "HOSTGAL_DDLR"],
    "position": ["RA", "DEC"],
    "mwebv": ["MWEBV", "MWEBV_ERR"],
    "photoz": ["HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR"],
    "specz": ["HOSTGAL_SPECZ", "HOSTGAL_SPECZ_ERR"],
}
SPECZ_COLUMNS = {"HOSTGAL_SPECZ", "HOSTGAL_SPECZ_ERR"}


def truth_column(name: str) -> bool:
    """Say whether a HEAD column gives away the true class, redshift or host.

    Such columns are never inputs unless ``allow_truth=True``. Spec-z columns are handled
    separately: they are allowed when every dataset was made with spec-z errors.

    Parameters
    ----------
    name : str
        HEAD column name.

    Returns
    -------
    bool
    """
    return (
        name.startswith("SIM_")
        or name.startswith(("REDSHIFT_HELIO", "REDSHIFT_FINAL"))
        or name in ("HOSTGAL_ZTRUE_LIB", "HOSTGAL_OBJID", "SNID", "PTROBS_MIN", "PTROBS_MAX")
    )


TARGETS = ("class", "redshift", "noiseless", "host")
ANCHORS = ("first_detection", "trigger", "peak", "first_point")
SHORTEN = ("even", "first", "last", "random", "brightest")


@dataclasses.dataclass
class Prepare:
    """How to turn objects into model inputs. All settings are saved with the export.

    Nothing is shown to the model by default, not even a redshift: list what it may see.

    Parameters
    ----------
    points : list of str, default ["time", "flux", "flux_err", "band"]
        Point columns (see the module description). ``time`` is always first.
    objects : list of str, default []
        Object column groups or HEAD column names. Empty by default (no redshift, no host).
    surveys : list of str, optional
        Keep only these surveys (default: all).
    window : tuple of float or None, default (-30.0, 100.0)
        (days before, days after) the anchor. None keeps the whole light curve.
    anchor : str, default "first_detection"
        ``first_detection``, ``trigger`` (MJD_TRIGGER), ``peak`` (brightest detection),
        ``first_point``, or a HEAD column with an MJD. Time 0 is the anchor.
    no_anchor : {"drop", "first_point"}, default "drop"
        What to do with objects without an anchor (e.g. no detection in the chosen surveys).
    max_points : int, optional
        Shorten longer light curves to this many points, as set by ``shorten``.
    shorten : {"even", "first", "last", "random", "brightest"}, default "even"
        Which points to keep: every k-th point, the first, the last, a random set (seeded per
        object) or the highest S/N.
    min_points : int, default 1
        Drop objects with fewer points left.
    min_snr : float, optional
        Drop points with a lower S/N.
    drop_saturated : bool, default False
        Drop saturated points.
    drop_negative_true_flux : bool, default False
        Drop points whose true flux is negative (for TRAIN_01-03, where these rows have too-small
        errors). This reads a truth column to choose rows, which is a small leak.
    targets : list of str, default ["class"]
        Any of ``class`` (needs ``classes``), ``redshift`` (SIM_REDSHIFT_CMB), ``noiseless``
        (the noiseless model flux from the TRUEGRID files) and ``host`` (host-galaxy columns,
        with a mask; use a ``host`` split, as host galaxies repeat).
    host_targets : list of str, default ["HOSTGAL_LOGMASS", "HOSTGAL_LOGSFR"]
        HEAD columns of the ``host`` target. They cannot also be inputs.
    true_curve_step : float, default 1.0
        Days between the times of the ``noiseless`` target.
    true_curve_span : tuple of float, optional
        (first, last) day of the ``noiseless`` target. Default: the window.
    true_curve_bands : {"observed", "all"}, default "observed"
        Bands of the ``noiseless`` target: those the object has points in, or every band of the
        band table that the file has.
    classes : str, dict or ClassMap, default "broad"
        Class map for the ``class`` target (see :class:`~elynx_data.classmap.ClassMap`).
    allow_truth : bool, default False
        Allow truth columns as inputs (for tests and diagnostics only).
    seed : int, default 0
        Seed for ``shorten="random"``.
    band_features : list of str, default []
        Facts about each band from the survey cards, stored once per band.
    curve_grid : tuple, default (1000.0, 300000.0, 128)
        (first, last wavelength in Angstrom, number of points) of the ``curve`` band feature,
        spaced evenly in log wavelength.
    cards : dict of str to str, optional
        Survey cards to add or replace: {survey label: YAML path}.

    Raises
    ------
    ValueError
        For an unknown column, anchor, target, band feature or choice.
    """

    points: list = dataclasses.field(default_factory=lambda: ["time", "flux", "flux_err", "band"])
    objects: list = dataclasses.field(default_factory=list)
    surveys: list | None = None
    window: tuple | None = (-30.0, 100.0)
    anchor: str = "first_detection"
    no_anchor: str = "drop"
    max_points: int | None = None
    shorten: str = "even"
    min_points: int = 1
    min_snr: float | None = None
    drop_saturated: bool = False
    drop_negative_true_flux: bool = False
    targets: list = dataclasses.field(default_factory=lambda: ["class"])
    host_targets: list = dataclasses.field(
        default_factory=lambda: ["HOSTGAL_LOGMASS", "HOSTGAL_LOGSFR"]
    )
    true_curve_step: float = 1.0
    true_curve_span: tuple | None = None
    true_curve_bands: str = "observed"
    classes: str | Path | dict | ClassMap | None = "broad"
    allow_truth: bool = False
    seed: int = 0
    band_features: list = dataclasses.field(default_factory=list)
    curve_grid: tuple = (1000.0, 300000.0, 128)
    cards: dict | None = None

    def __post_init__(self):
        self.points = ["time"] + [p for p in self.points if p != "time"]
        bad = [p for p in self.points if p not in POINT_COLUMNS]
        if bad:
            raise ValueError(f"unknown point columns {bad}; choose from {POINT_COLUMNS}")
        if not self.allow_truth and TRUTH_POINT_COLUMNS & set(self.points):
            raise ValueError(
                f"{sorted(TRUTH_POINT_COLUMNS & set(self.points))} reveal the truth; set "
                f"allow_truth=True"
            )
        if self.anchor not in ANCHORS and not self.anchor.isupper():
            raise ValueError(f"anchor must be one of {ANCHORS} or a HEAD column name (upper case)")
        if self.no_anchor not in ("drop", "first_point"):
            raise ValueError("no_anchor must be 'drop' or 'first_point'")
        if self.shorten not in SHORTEN:
            raise ValueError(f"shorten must be one of {SHORTEN}")
        if self.window is not None:
            self.window = (float(self.window[0]), float(self.window[1]))
            if self.window[0] >= self.window[1]:
                raise ValueError(
                    "window must be (start, end) with start < end, in days from the anchor"
                )
        bad = [t for t in self.targets if t not in TARGETS]
        if bad:
            raise ValueError(f"unknown targets {bad}; available: {', '.join(TARGETS)}")
        if "noiseless" in self.targets:
            span = self.true_curve_span if self.true_curve_span is not None else self.window
            if span is None:
                raise ValueError(
                    "target 'noiseless' needs a window or true_curve_span (start, end) in days"
                )
            self.true_curve_span = (float(span[0]), float(span[1]))
            if self.true_curve_step <= 0 or self.true_curve_span[0] >= self.true_curve_span[1]:
                raise ValueError(
                    "true_curve_step must be > 0 and true_curve_span must be (start, end) "
                    "with start < end"
                )
            if self.true_curve_bands not in ("observed", "all"):
                raise ValueError("true_curve_bands must be 'observed' or 'all'")
        if self.surveys is not None:
            self.surveys = [s.upper() for s in self.surveys]
        from elynx_data.surveycard import BAND_FEATURES

        bad = [f for f in self.band_features if f not in BAND_FEATURES]
        if bad:
            raise ValueError(f"unknown band features {bad}; choose from {BAND_FEATURES}")
        self.curve_grid = (
            float(self.curve_grid[0]),
            float(self.curve_grid[1]),
            int(self.curve_grid[2]),
        )
        if self.cards is not None:
            self.cards = {str(k).upper(): str(v) for k, v in self.cards.items()}

    def true_curve_times(self) -> np.ndarray:
        """Times of the noiseless-curve target.

        Returns
        -------
        numpy.ndarray
            Days from the anchor, every ``true_curve_step`` days across ``true_curve_span`` (or the
            window).
        """
        if self.true_curve_span is None:
            raise ValueError("true_curve_span is not set (the noiseless target sets it)")
        a, b = self.true_curve_span
        return (
            a
            + self.true_curve_step
            * np.arange(int(np.floor((b - a) / self.true_curve_step + 1e-9)) + 1)
        ).astype(np.float32)

    def needs_cards(self) -> bool:
        """Say whether the export needs survey cards.

        Returns
        -------
        bool
            True if band features, or the point columns exptime, psf_fwhm or sky_noise, are asked
            for.
        """
        return bool(self.band_features) or bool(
            {"exptime", "psf_fwhm", "sky_noise"} & set(self.points)
        )

    # ------------------------------------------------------------------ object columns
    def object_columns(self, specz_ok: bool) -> list[str]:
        """HEAD columns the model sees, in order.

        Parameters
        ----------
        specz_ok : bool
            True if every dataset has realistic spec-z errors, so spec-z may be an input.

        Returns
        -------
        list of str

        Raises
        ------
        ValueError
            If a column gives away the answer, or is also a host target.
        """
        cols = []
        for item in self.objects:
            cols += OBJECT_GROUPS.get(item, [item])
        cols = list(dict.fromkeys(cols))
        if "host" in self.targets:
            both = sorted(set(cols) & set(self.host_targets))
            if both:
                raise ValueError(f"{both} are host targets, so they cannot also be inputs")
        if not self.allow_truth:
            leak = [c for c in cols if truth_column(c)]
            if leak:
                raise ValueError(
                    f"{leak} reveal the true class, redshift or host; set "
                    f"allow_truth=True to use them"
                )
            if SPECZ_COLUMNS & set(cols) and not specz_ok:
                raise ValueError(
                    "spec-z equals the true redshift in datasets made without spec-z "
                    "errors (TRAIN_01-03); "
                    "use photoz, or allow_truth=True"
                )
        return cols

    def to_dict(self) -> dict:
        """All settings, as saved in the export's manifest.

        Returns
        -------
        dict
            The class map is written out in full.
        """
        d = dataclasses.asdict(self)
        cm = d.pop("classes")
        d["classes"] = cm.to_dict() if hasattr(cm, "to_dict") else cm
        return d

    # ------------------------------------------------------------------ one object
    def object_points(
        self, ph: dict, head_row: dict, key: tuple
    ) -> tuple[dict, float] | tuple[None, str]:
        """Points of one object after cleaning, anchoring, windowing and shortening.

        Parameters
        ----------
        ph : dict of str to numpy.ndarray
            Column -> array for this object's observations (sorted by time), with ``band_index``.
        head_row : dict
            The object's HEAD row.
        key : tuple
            (dataset, SNID), used to seed ``shorten="random"``.

        Returns
        -------
        tuple
            (columns, anchor MJD), or (None, reason) if the object is dropped.
        """
        mjd, flux, err = ph["MJD"], ph["FLUXCAL"], ph["FLUXCALERR"]
        keep = np.isfinite(flux) & np.isfinite(err) & np.isfinite(mjd) & (err > 0)
        if self.surveys is not None:
            keep &= np.isin(ph["SURVEY"], self.surveys)
        flag = ph["PHOTFLAG"]
        if self.drop_saturated:
            keep &= (flag & PHOTFLAG_SATURATED) == 0
        if self.min_snr is not None:
            keep &= flux / err >= self.min_snr
        if self.drop_negative_true_flux and "SIM_FLUXCAL_TRUE" in ph:
            keep &= ~(ph["SIM_FLUXCAL_TRUE"] < 0)
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            return None, "no points"
        det = (flag[idx] & PHOTFLAG_DETECT) != 0

        anchor = None
        if self.anchor == "first_detection":
            anchor = mjd[idx][det].min() if det.any() else None
        elif self.anchor == "peak":
            if det.any():
                d = idx[det]
                anchor = mjd[d][np.argmax(flux[d])]
        elif self.anchor == "first_point":
            anchor = mjd[idx].min()
        else:
            col = "MJD_TRIGGER" if self.anchor == "trigger" else self.anchor
            v = head_row.get(col)
            anchor = float(v) if v is not None and np.isfinite(v) and v > 0 else None
        if anchor is None:
            if self.no_anchor == "drop":
                return None, "no anchor"
            anchor = mjd[idx].min()

        t = mjd[idx] - anchor
        if self.window is not None:
            w = (t >= self.window[0]) & (t <= self.window[1])
            idx, t = idx[w], t[w]
        if len(idx) > (self.max_points or len(idx)):
            sel = self._shorten(idx, flux, err, key)
            idx, t = idx[sel], t[sel]
        if len(idx) < self.min_points:
            return None, "too few points"

        out = {"time": t.astype(np.float32)}
        for p in self.points[1:]:
            if p == "band":
                out[p] = ph["band_index"][idx].astype(np.int16)
            elif p == "detected":
                out[p] = (flag[idx] & PHOTFLAG_DETECT) != 0
            elif p == "saturated":
                out[p] = (flag[idx] & PHOTFLAG_SATURATED) != 0
            elif p in CONVERTED:
                out[p] = self._converted(p, ph, idx)
            elif p == "exptime" and "EXPTIME" not in ph:
                out[p] = (
                    ph["_card_exptime"][idx].astype(np.float32)
                    if "_card_exptime" in ph
                    else np.full(len(idx), np.nan, np.float32)
                )
                # typical value from the card, not this observation's
                out["exptime_mask"] = np.zeros(len(idx), bool)
            else:
                src = POINT_SOURCES[p]
                v = (
                    ph[src][idx].astype(np.float32)
                    if src in ph
                    else np.full(len(idx), np.nan, np.float32)
                )
                out[p] = v
        return out, float(anchor)

    @staticmethod
    def _converted(p, ph, idx) -> np.ndarray:
        from elynx_data import surveycard as sc

        if any(c not in ph for c in CONVERTED[p]):
            return np.full(len(idx), np.nan, np.float32)
        pix = ph["_pixel_scale"][idx] if "_pixel_scale" in ph else np.full(len(idx), np.nan)
        if p == "psf_fwhm":
            v = sc.psf_fwhm_arcsec(ph["PSF_SIG1"][idx], pix)
        elif p == "sky_noise":
            v = sc.sky_noise_njy(ph["SKY_SIG"][idx], ph["ZEROPT"][idx], pix)
        else:
            v = sc.njy_per_electron(ph["ZEROPT"][idx])
        return np.asarray(v, np.float32)

    def _shorten(self, idx, flux, err, key) -> np.ndarray:
        n, m = len(idx), cast(int, self.max_points)
        if self.shorten == "first":
            return np.arange(m)
        if self.shorten == "last":
            return np.arange(n - m, n)
        if self.shorten == "even":
            return np.unique(np.round(np.linspace(0, n - 1, m)).astype(int))
        if self.shorten == "brightest":
            return np.sort(np.argsort(-(flux[idx] / err[idx]), kind="stable")[:m])
        rng = np.random.default_rng(
            [self.seed, zlib.crc32(str(key[0]).encode()), zlib.crc32(str(key[1]).encode())]
        )
        return np.sort(rng.choice(n, m, replace=False))


def object_values(head: dict, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Values of the chosen object columns for one object.

    Parameters
    ----------
    head : dict
        The object's HEAD row.
    cols : list of str
        Columns to read.

    Returns
    -------
    values : numpy.ndarray
        float32; missing values are 0.
    present : numpy.ndarray
        bool; False where a value is missing (NaN, or -9, -99, -999).
    """
    v = np.array([head.get(c, np.nan) for c in cols], dtype=np.float64)
    ok = np.isfinite(v) & ~np.isin(v, MISSING_MARKERS)
    return np.where(ok, v, 0.0).astype(np.float32), ok
