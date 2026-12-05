"""Prepare: the settings that turn one object's observations into model inputs.

Nothing is assumed: the user lists which point columns and which object columns the model sees.
Columns that reveal the true answer are refused unless ``allow_truth=True``.

Point columns (one value per observation; names on the left)::

    time       days since the anchor (always included)
    flux       FLUXCAL            flux_err   FLUXCALERR
    band       index into the export's band table (survey + filter)
    detected   S/N >= 5 (PHOTFLAG bit 4096)       saturated  PHOTFLAG bit 1024
    psf_sig    PSF_SIG1           sky_sig    SKY_SIG        zeropt   ZEROPT
    exptime    EXPTIME [s]. Datasets made before elynx 0.3.0 have none: the survey card's typical value for the band
               is used instead, and exptime_mask is False for those points.
    psf_fwhm   PSF full width at half maximum [arcsec]     (from PSF_SIG1 and the card's pixel scale)
    sky_noise  sky noise [nJy in 1 square arcsec]          (from SKY_SIG, ZEROPT and the card's pixel scale)
    njy_per_e  flux [nJy] of one electron                  (from ZEROPT)
               These three are in the same units for every survey; psf_sig, sky_sig and zeropt are not.
    true_flux  SIM_FLUXCAL_TRUE   (truth: needs allow_truth)

Band features (``band_features``): facts about each band from the survey cards (see ``elynx_data.surveycard``),
stored once per band, not per point. Set ``cards`` to add or replace cards ({survey label: YAML path}).

Object column groups (or single HEAD column names)::

    host_mags, host_mag_errs, host_properties, host_position, position, mwebv, photoz, specz

Missing values (NaN, or the elynx markers -9, -99, -999) get a mask.
"""

from __future__ import annotations

import dataclasses
import zlib

import numpy as np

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
MASKED_POINT_COLUMNS = (
    "exptime",
    "psf_fwhm",
    "sky_noise",
)  # can be missing: stored with <name>_mask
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
    """HEAD columns that give away the true class, redshift or host (never inputs without allow_truth).

    Spec-z columns are handled separately (allowed when every dataset was made with spec-z errors)."""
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

    * ``points``: point columns (see module help). ``time`` is always first.
    * ``objects``: object column groups or HEAD column names. Empty by default (no redshift, no host).
    * ``surveys``: keep only these surveys (default: all).
    * ``window``: (days before, days after) the anchor; None keeps the whole light curve.
    * ``anchor``: ``first_detection`` (default), ``trigger`` (MJD_TRIGGER), ``peak`` (brightest detection),
      ``first_point``, or a HEAD column with an MJD. Time 0 is the anchor.
    * ``no_anchor``: objects without an anchor (e.g. no detection in the chosen surveys): ``drop`` or ``first_point``.
    * ``max_points``: shorten longer light curves with ``shorten``: ``even`` (every k-th point), ``first``, ``last``,
      ``random`` (seeded per object), ``brightest`` (highest S/N).
    * ``min_points``: drop objects with fewer points left (default 1).
    * cleaning: ``min_snr`` (drop points below), ``drop_saturated``, ``drop_negative_true_flux`` (for TRAIN_01-03,
      where these rows have too-small errors; this reads a truth column to choose rows, which is a small leak).
    * ``targets``: any of
        - ``class`` (needs ``classes``),
        - ``redshift`` (true redshift, SIM_REDSHIFT_CMB),
        - ``noiseless``: the noiseless model flux (from the TRUEGRID files) on a grid of times from the anchor:
          ``true_curve_span`` (default: the window) every ``true_curve_step`` days, in the bands the object has points
          in (``true_curve_bands="observed"``) or every band of the band table that the file has (``"all"``),
        - ``host``: host-galaxy columns (``host_targets``, default stellar mass and star-formation rate), with a mask.
          Use a ``host`` split, as host galaxies repeat.
    * ``allow_truth``: allow truth columns as inputs (for tests and diagnostics only).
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
    classes: object = "broad"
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
        """Times (days from the anchor) of the noiseless-curve target."""
        a, b = self.true_curve_span
        return (
            a
            + self.true_curve_step
            * np.arange(int(np.floor((b - a) / self.true_curve_step + 1e-9)) + 1)
        ).astype(np.float32)

    def needs_cards(self) -> bool:
        return bool(self.band_features) or bool(
            {"exptime", "psf_fwhm", "sky_noise"} & set(self.points)
        )

    # ------------------------------------------------------------------ object columns
    def object_columns(self, specz_ok: bool) -> list[str]:
        """HEAD columns the model sees, in order. ``specz_ok``: every dataset has realistic spec-z errors."""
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
        d = dataclasses.asdict(self)
        cm = d.pop("classes")
        d["classes"] = cm.to_dict() if hasattr(cm, "to_dict") else cm
        return d

    # ------------------------------------------------------------------ one object
    def object_points(
        self, ph: dict, head_row: dict, key: tuple
    ) -> tuple[dict, float] | tuple[None, str]:
        """Points of one object after cleaning, anchoring, windowing and shortening.

        ``ph``: column -> array for this object's observations (time-sorted), with ``band_index``.
        Returns (columns, anchor MJD), or (None, reason) if the object is dropped."""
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
                out["exptime_mask"] = np.zeros(
                    len(idx), bool
                )  # typical value from the card, not this observation's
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
        n, m = len(idx), self.max_points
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
    """(values, present) for the chosen object columns of one object; missing -> 0 and present False."""
    v = np.array([head.get(c, np.nan) for c in cols], dtype=np.float64)
    ok = np.isfinite(v) & ~np.isin(v, MISSING_MARKERS)
    return np.where(ok, v, 0.0).astype(np.float32), ok
