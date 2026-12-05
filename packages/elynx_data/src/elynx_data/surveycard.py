"""Survey cards: facts about a survey that a model can read, so it can be used on a survey it has never seen.

A card is a YAML file plus a CSV of filter response curves (see ``cards/README.md``). The 7 simulated surveys come
with the package (made by ``elynx survey-cards``). For a new survey, write a card and check it with
``SurveyCard.validate()``.

Band features (``band_features``) turn cards into one fixed-size row of numbers per band. They are the same size
for every band and every survey, and need no training. Choose any of:

    curve          the response curve on a fixed wavelength grid (log-spaced), scaled so its peak is 1
    curve_summary  log10 pivot wavelength [Angstrom], width / pivot, skewness
    throughput     peak throughput (0-1)
    depth          5-sigma depth [AB mag], median over visits
    psf            log10 PSF FWHM [arcsec], median
    sky            log10 sky noise [nJy in 1 square arcsec], median
    exposure       log10 exposure time [s], median
    saturation     saturation limit [AB mag]
    pixel_scale    log10 pixel size [arcsec]
    aperture       log10 telescope diameter [m]
    space          1 for a space telescope, 0 for the ground

Missing values get a mask (False = missing). Unit conversion for per-observation columns: ``psf_fwhm_arcsec``,
``sky_noise_njy`` and ``njy_per_electron`` below.
"""

from __future__ import annotations

import io
from importlib import resources
from pathlib import Path

import numpy as np

BAND_FEATURES = [
    "curve",
    "curve_summary",
    "throughput",
    "depth",
    "psf",
    "sky",
    "exposure",
    "saturation",
    "pixel_scale",
    "aperture",
    "space",
]
DEFAULT_GRID = (1000.0, 300000.0, 128)  # 0.1 to 30 micron, log-spaced, in Angstrom
FLUXCAL_ZP = 31.4
GAUSS_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))
REQUIRED = ["card_format", "survey", "bands"]
BAND_FIELDS = [
    "depth_5sigma_mag",
    "psf_fwhm_arcsec",
    "sky_noise_njy_per_arcsec",
    "exposure_s",
    "saturation_mag",
    "pixel_scale_arcsec",
]


def builtin_cards() -> list[str]:
    """Labels of the cards that come with the package (LSST, ZTF, ...)."""
    return sorted(
        p.name[:-5]
        for p in resources.files("elynx_data.cards").iterdir()
        if p.name.endswith(".yaml")
    )


def _median(v):
    """The p50 of a percentile block, or a plain number; None if missing."""
    if isinstance(v, dict):
        v = v.get("p50")
    return None if v is None else float(v)


def approximate_curve(shape: str, center_a: float, width_a: float, n: int = 201) -> np.ndarray:
    """A made-up response curve for a band whose real one is unknown: ``gaussian`` (width = FWHM) or ``tophat``."""
    lo, hi = center_a - 1.5 * width_a, center_a + 1.5 * width_a
    w = np.linspace(max(lo, 1.0), hi, n)
    if shape == "gaussian":
        t = np.exp(-0.5 * ((w - center_a) / (width_a / GAUSS_SIGMA_TO_FWHM)) ** 2)
    elif shape == "tophat":
        t = (np.abs(w - center_a) <= width_a / 2).astype(float)
    else:
        raise ValueError("shape must be 'gaussian' or 'tophat'")
    return np.column_stack([w, t])


class SurveyCard:
    """One survey's card: ``info`` (the YAML as a dict) and ``curves`` (band -> array [n, 2]: Angstrom, throughput)."""

    def __init__(self, info: dict, curves: dict):
        self.info, self.curves = info, curves
        self.approximate = {
            b for b, d in info["bands"].items() if isinstance(d, dict) and d.get("approx_curve")
        }

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, spec) -> SurveyCard:
        """A built-in card by survey label (``"LSST"``), or a path to a card's YAML file."""
        import yaml

        if isinstance(spec, str) and spec.upper() in builtin_cards():
            root = resources.files("elynx_data.cards")
            info = yaml.safe_load(root.joinpath(spec.upper() + ".yaml").read_text())
            curve_text = (
                root.joinpath(info["curves"]["file"]).read_text() if info.get("curves") else None
            )
        else:
            path = Path(spec)
            if not path.exists():
                raise ValueError(
                    f"no card {spec!r}; built-in cards: {builtin_cards()}, or give a YAML file"
                )
            info = yaml.safe_load(path.read_text())
            f = (info.get("curves") or {}).get("file")
            curve_text = (
                (path.parent / f).read_text() if f and (path.parent / f).exists() else None
            )
        curves = cls._read_curves(curve_text) if curve_text else {}
        for b, d in (info.get("bands") or {}).items():
            ap = (d or {}).get("approx_curve")
            if ap and b not in curves:
                curves[b] = approximate_curve(
                    ap.get("shape", "gaussian"), float(ap["center_A"]), float(ap["width_A"])
                )
        return cls(info, curves)

    @staticmethod
    def _read_curves(text: str) -> dict:
        import pandas as pd

        df = pd.read_csv(io.StringIO(text), dtype={"band": str})
        return {
            b: g[["wavelength_A", "throughput"]].to_numpy(float)
            for b, g in df.groupby("band", sort=False)
        }

    @property
    def survey(self) -> str:
        return str(self.info["survey"]).upper()

    @property
    def bands(self) -> list[str]:
        return list(self.info["bands"])

    # ------------------------------------------------------------------ checks
    def validate(self, strict: bool = True) -> list[str]:
        """Problems with the card (empty list if none). With ``strict``, raise ValueError if there are any."""
        bad = [f"missing field {k!r}" for k in REQUIRED if k not in self.info]
        for b in self.info.get("bands") or {}:
            d = self.info["bands"][b] or {}
            c = self.curves.get(b)
            if c is None:
                bad.append(f"band {b}: no response curve (give one in the CSV, or approx_curve)")
            else:
                if len(c) < 3 or np.any(np.diff(c[:, 0]) <= 0):
                    bad.append(f"band {b}: curve wavelengths must increase (at least 3 points)")
                if np.any(c[:, 1] < 0) or np.nanmax(c[:, 1]) > 1.5 or not np.nanmax(c[:, 1]) > 0:
                    bad.append(f"band {b}: throughput must be between 0 and 1")
            for k in BAND_FIELDS:
                v = d.get(k)
                if (
                    isinstance(v, dict)
                    and all(q in v for q in ("p10", "p50", "p90"))
                    and not v["p10"] <= v["p50"] <= v["p90"]
                ):
                    bad.append(f"band {b}: {k} percentiles are not in order")
            if d.get("pixel_scale_arcsec") is not None and not float(d["pixel_scale_arcsec"]) > 0:
                bad.append(f"band {b}: pixel_scale_arcsec must be positive")
        if strict and bad:
            raise ValueError(f"card {self.info.get('survey')}: " + "; ".join(bad))
        return bad

    # ------------------------------------------------------------------ one band
    def curve_summary(self, band: str) -> dict:
        """Pivot wavelength [Angstrom] (photon-counting), mean, width (standard deviation) and skewness of a curve."""
        c = self.curves[band]
        w, t = c[:, 0], np.clip(c[:, 1], 0, None)
        a = np.trapezoid(t, w)
        mean = np.trapezoid(t * w, w) / a
        sd = np.sqrt(np.trapezoid(t * (w - mean) ** 2, w) / a)
        skew = np.trapezoid(t * (w - mean) ** 3, w) / a / sd**3
        pivot = np.sqrt(np.trapezoid(t * w, w) / np.trapezoid(t / w, w))
        return {
            "pivot_A": float(pivot),
            "mean_A": float(mean),
            "width_A": float(sd),
            "skew": float(skew),
            "peak": float(t.max()),
        }

    def curve_on_grid(self, band: str, grid=DEFAULT_GRID) -> np.ndarray:
        """The curve on ``grid`` = (start, end, n) in Angstrom, log-spaced, scaled so its peak is 1 (0 outside it)."""
        g = np.geomspace(grid[0], grid[1], int(grid[2]))
        c = self.curves[band]
        # average the curve over each grid cell, so narrow bands do not fall between grid points
        edges = np.sqrt(g[1:] * g[:-1])
        edges = np.concatenate([[g[0] ** 2 / edges[0]], edges, [g[-1] ** 2 / edges[-1]]])
        fine = np.linspace(c[0, 0], c[-1, 0], max(len(c), 4000))
        tf = np.interp(fine, c[:, 0], np.clip(c[:, 1], 0, None))
        k = np.searchsorted(edges, fine) - 1
        ok = (k >= 0) & (k < len(g))
        out = np.bincount(k[ok], weights=tf[ok], minlength=len(g)) / np.maximum(
            np.bincount(k[ok], minlength=len(g)), 1
        )
        return out / out.max() if out.max() > 0 else out

    def band_value(self, band: str, field: str):
        """The median value of a band field (see the card's ``units``); None if missing."""
        return _median((self.info["bands"].get(band) or {}).get(field))

    def band_features(
        self, band: str, features, grid=DEFAULT_GRID
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """(values, present, names) for one band."""
        vals, mask, names = [], [], []

        def add(name, v):
            names.append(name)
            ok = v is not None and np.isfinite(v)
            vals.append(float(v) if ok else 0.0)
            mask.append(bool(ok))

        def log10(v):
            return None if v is None or not v > 0 else float(np.log10(v))

        for f in features:
            if f not in BAND_FEATURES:
                raise ValueError(f"unknown band feature {f!r}; choose from {BAND_FEATURES}")
            have = band in self.curves
            if f == "curve":
                cg = self.curve_on_grid(band, grid) if have else np.zeros(int(grid[2]))
                for k, v in enumerate(cg):
                    add(f"curve_{k}", v if have else None)
            elif f == "curve_summary":
                s = self.curve_summary(band) if have else {}
                add("log10_pivot_A", log10(s.get("pivot_A")))
                add("width_over_pivot", s["width_A"] / s["pivot_A"] if have else None)
                add("skew", s.get("skew"))
            elif f == "throughput":
                add("peak_throughput", self.curve_summary(band)["peak"] if have else None)
            elif f == "depth":
                add("depth_5sigma_mag", self.band_value(band, "depth_5sigma_mag"))
            elif f == "psf":
                add("log10_psf_fwhm_arcsec", log10(self.band_value(band, "psf_fwhm_arcsec")))
            elif f == "sky":
                add(
                    "log10_sky_noise_njy", log10(self.band_value(band, "sky_noise_njy_per_arcsec"))
                )
            elif f == "exposure":
                add("log10_exposure_s", log10(self.band_value(band, "exposure_s")))
            elif f == "saturation":
                add("saturation_mag", self.band_value(band, "saturation_mag"))
            elif f == "pixel_scale":
                add("log10_pixel_scale_arcsec", log10(self.band_value(band, "pixel_scale_arcsec")))
            elif f == "aperture":
                add("log10_aperture_m", log10(self.info.get("aperture_m")))
            elif f == "space":
                site = self.info.get("site")
                add("space", None if site not in ("space", "ground") else float(site == "space"))
        return np.array(vals, np.float32), np.array(mask, bool), names


def load_cards(surveys, extra=None) -> dict:
    """Cards for these survey labels: from ``extra`` (label -> SurveyCard or YAML path) first, then built-in ones.
    Surveys without a card are left out."""
    out = {}
    extra = {k.upper(): v for k, v in (extra or {}).items()}
    for s in surveys:
        s = str(s).upper()
        if s in extra:
            out[s] = extra[s] if isinstance(extra[s], SurveyCard) else SurveyCard.load(extra[s])
        elif s in builtin_cards():
            out[s] = SurveyCard.load(s)
    return out


def band_feature_table(bands, features, cards: dict, grid=DEFAULT_GRID):
    """Features of every row of a band table (columns ``survey``, ``band``): (values [n_bands, n], mask, names).
    Bands with no card (or not in their card) are all-missing."""
    rows, masks, names = [], [], None
    for survey, band in zip(bands["survey"], bands["band"], strict=True):
        card = cards.get(str(survey).upper())
        if card is not None and band in card.info["bands"]:
            v, m, names = card.band_features(band, features, grid)
        else:
            v = m = None
        rows.append(v)
        masks.append(m)
    if names is None:  # no band has a card: build the names from an empty card
        _, _, names = SurveyCard({"survey": "-", "bands": {"-": {}}}, {}).band_features(
            "-", features, grid
        )
    n = len(names)
    vals = (
        np.stack([r if r is not None else np.zeros(n, np.float32) for r in rows])
        if rows
        else np.zeros((0, n), np.float32)
    )
    mask = (
        np.stack([m if m is not None else np.zeros(n, bool) for m in masks])
        if masks
        else np.zeros((0, n), bool)
    )
    return vals, mask, names


# ---------------------------------------------------------------------- per-observation unit
# conversion
def psf_fwhm_arcsec(psf_sig1_pix, pixel_scale_arcsec):
    """PHOT PSF_SIG1 [pixels, Gaussian sigma with the same effective area] -> PSF FWHM [arcsec]."""
    return np.asarray(psf_sig1_pix, float) * GAUSS_SIGMA_TO_FWHM * pixel_scale_arcsec


def njy_per_electron(zeropt):
    """PHOT ZEROPT [AB mag giving 1 electron] -> flux [nJy] of 1 electron."""
    return 10.0 ** (-0.4 * (np.asarray(zeropt, float) - FLUXCAL_ZP))


def sky_noise_njy(sky_sig_e, zeropt, pixel_scale_arcsec):
    """PHOT SKY_SIG [electrons per pixel] -> sky noise [nJy] summed over 1 square arcsecond."""
    return np.asarray(sky_sig_e, float) * njy_per_electron(zeropt) / pixel_scale_arcsec
