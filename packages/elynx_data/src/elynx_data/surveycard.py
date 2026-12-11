"""Survey cards: facts about a survey that a model can read.

With them a model can be used on a survey it has never seen. A card is a YAML file plus a
CSV of filter response curves (see ``cards/README.md``). The 7 simulated surveys come with
the package (made by ``elynx survey-cards``). For a new survey, write a card and check it
with ``SurveyCard.validate()``.

Band features (``band_features``) turn cards into one fixed-size row of numbers per band.
They are the same size for every band and every survey, and need no training. Choose any
of::

    curve          the response curve on a fixed wavelength grid (log-spaced),
                   scaled so its peak is 1
    curve_summary  log10 pivot wavelength [Angstrom], width / pivot, skewness
    skew_robust    lopsidedness from the wavelengths that hold 10%, 50% and 90% of the
                   curve's area: (q90 + q10 - 2 q50) / (q90 - q10), from -1 to 1; unlike
                   ``skewness`` it hardly changes with a faint tail far from the band
    throughput     peak throughput (0-1)
    depth          5-sigma depth [AB mag], median over visits
    psf            log10 PSF FWHM [arcsec], median
    sky            log10 sky noise [nJy in 1 square arcsec], median
    exposure       log10 exposure time [s], median
    saturation     saturation limit [AB mag]
    pixel_scale    log10 pixel size [arcsec]
    aperture       log10 telescope diameter [m]
    space          1 for a space telescope, 0 for the ground

Missing values get a mask (False = missing). Unit conversion for per-observation columns:
:func:`psf_fwhm_arcsec`, :func:`sky_noise_njy` and :func:`njy_per_electron`.
"""

from __future__ import annotations

import io
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pandas as pd

BAND_FEATURES = [
    "curve",
    "curve_summary",
    "skew_robust",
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
    """Labels of the cards that come with the package.

    Returns
    -------
    list of str
        For example ``["DECAM", "EUCLID", ..., "ZTF"]``.
    """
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
    """A made-up response curve for a band whose real one is unknown.

    Parameters
    ----------
    shape : {"gaussian", "tophat"}
    center_a : float
        Center [Angstrom].
    width_a : float
        Width [Angstrom]; the FWHM for ``gaussian``.
    n : int, default 201
        Number of points.

    Returns
    -------
    numpy.ndarray
        [n, 2]: wavelength [Angstrom] and throughput (peak 1).

    Raises
    ------
    ValueError
        For another shape.
    """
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
    """One survey's card.

    Parameters
    ----------
    info : dict
        The card's YAML, as a dict.
    curves : dict of str to numpy.ndarray
        Band -> [n, 2] array: wavelength [Angstrom] and throughput.
    """

    def __init__(self, info: dict, curves: dict):
        self.info, self.curves = info, curves
        self.approximate = {
            b for b, d in info["bands"].items() if isinstance(d, dict) and d.get("approx_curve")
        }

    @property
    def includes_atmosphere(self) -> bool | dict | None:
        """Whether the curves include the atmosphere.

        ``True`` or ``False`` for the whole survey, a dict band -> bool when bands differ, and
        ``None`` for space surveys or cards made before this was recorded (elynx 0.4, issue #55).
        """
        return (self.info.get("curves") or {}).get("includes_atmosphere")

    @property
    def notes(self) -> list[str]:
        """The card's plain-language notes (empty for cards made before they were added)."""
        return list(self.info.get("notes") or [])

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, spec: str | Path) -> SurveyCard:
        """Load a card.

        Parameters
        ----------
        spec : str or Path
            A built-in card by survey label (``"LSST"``), or the path of a card's YAML file.

        Returns
        -------
        SurveyCard

        Raises
        ------
        ValueError
            If there is no such card.
        """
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
        """The survey label, in upper case."""
        return str(self.info["survey"]).upper()

    @property
    def bands(self) -> list[str]:
        """The card's band names."""
        return list(self.info["bands"])

    # ------------------------------------------------------------------ checks
    def validate(self, strict: bool = True) -> list[str]:
        """Check the card.

        Parameters
        ----------
        strict : bool, default True
            Raise if there are problems.

        Returns
        -------
        list of str
            The problems found; empty if none.

        Raises
        ------
        ValueError
            With ``strict``, if there are problems.
        """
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
        """Numbers that describe a band's response curve.

        Parameters
        ----------
        band : str

        Returns
        -------
        dict
            Pivot wavelength [Angstrom] (photon-counting), mean, width (standard deviation),
            skewness, robust skewness (``skew_robust``, see the module description) and peak.
        """
        c = self.curves[band]
        w, t = c[:, 0], np.clip(c[:, 1], 0, None)
        a = np.trapezoid(t, w)
        mean = np.trapezoid(t * w, w) / a
        sd = np.sqrt(np.trapezoid(t * (w - mean) ** 2, w) / a)
        skew = np.trapezoid(t * (w - mean) ** 3, w) / a / sd**3
        pivot = np.sqrt(np.trapezoid(t * w, w) / np.trapezoid(t / w, w))
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (t[1:] + t[:-1]) * np.diff(w))])
        q10, q50, q90 = np.interp([0.1, 0.5, 0.9], cum / cum[-1], w)
        return {
            "pivot_A": float(pivot),
            "mean_A": float(mean),
            "width_A": float(sd),
            "skew": float(skew),
            "skew_robust": float((q90 + q10 - 2.0 * q50) / (q90 - q10)),
            "peak": float(t.max()),
        }

    def curve_on_grid(
        self, band: str, grid: tuple[float, float, int] = DEFAULT_GRID
    ) -> np.ndarray:
        """A band's response curve on a fixed grid.

        Parameters
        ----------
        band : str
        grid : tuple, default (1000.0, 300000.0, 128)
            (start, end in Angstrom, number of points), log-spaced.

        Returns
        -------
        numpy.ndarray
            Scaled so the peak is 1; 0 outside the curve.
        """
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
        top = np.max(out)
        return out / top if top > 0 else out

    def band_value(self, band: str, field: str) -> float | None:
        """The median value of a band field.

        Parameters
        ----------
        band : str
        field : str
            A field of the card's ``bands`` section (see its ``units``), e.g. ``depth_5sigma_mag``.

        Returns
        -------
        float or None
            None if missing.
        """
        return _median((self.info["bands"].get(band) or {}).get(field))

    def band_features(
        self, band: str, features: Iterable[str], grid: tuple[float, float, int] = DEFAULT_GRID
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Band features of one band.

        Parameters
        ----------
        band : str
        features : list of str
            Any of the band features (see the module description).
        grid : tuple, default (1000.0, 300000.0, 128)
            Grid of the ``curve`` feature.

        Returns
        -------
        values : numpy.ndarray
        present : numpy.ndarray
            bool; False where a value is missing.
        names : list of str

        Raises
        ------
        ValueError
            For an unknown feature.
        """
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
            elif f == "skew_robust":
                add("skew_robust", self.curve_summary(band)["skew_robust"] if have else None)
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


def load_cards(
    surveys: Iterable[str], extra: dict[str, SurveyCard | str | Path] | None = None
) -> dict:
    """Cards for some survey labels.

    Parameters
    ----------
    surveys : list of str
        Survey labels.
    extra : dict, optional
        Label -> SurveyCard or YAML path; used before the built-in cards.

    Returns
    -------
    dict of str to SurveyCard
        Surveys without a card are left out.
    """
    out: dict[str, SurveyCard] = {}
    extra = {k.upper(): v for k, v in (extra or {}).items()}
    for s in surveys:
        s = str(s).upper()
        if s in extra:
            e = extra[s]
            out[s] = e if isinstance(e, SurveyCard) else SurveyCard.load(e)
        elif s in builtin_cards():
            out[s] = SurveyCard.load(s)
    return out


def export_cards(export_dir: str | Path, manifest: dict, surveys: Iterable[str]) -> dict:
    """The survey cards an export was made with.

    Cards copied into the export (``cards/``, e.g. those of made-up surveys) come first, then the
    cards given in ``Prepare(cards=...)``, then the built-in cards.

    Parameters
    ----------
    export_dir : str or Path
    manifest : dict
        The export's manifest.
    surveys : list of str
        Survey labels.

    Returns
    -------
    dict of str to SurveyCard
        Surveys without a card are left out.
    """
    extra: dict[str, SurveyCard | str | Path] = {
        str(k).upper(): Path(export_dir) / v for k, v in (manifest.get("card_files") or {}).items()
    }
    for k, v in ((manifest.get("prepare") or {}).get("cards") or {}).items():
        extra.setdefault(str(k).upper(), v)
    return load_cards(surveys, extra)


def band_feature_table(
    bands: pd.DataFrame,
    features: Iterable[str],
    cards: dict,
    grid: tuple[float, float, int] = DEFAULT_GRID,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Band features of every row of a band table.

    Parameters
    ----------
    bands : pandas.DataFrame
        Columns ``survey`` and ``band``.
    features : list of str
    cards : dict of str to SurveyCard
    grid : tuple, default (1000.0, 300000.0, 128)

    Returns
    -------
    values : numpy.ndarray
        [n_bands, n_features]. Bands with no card (or not in their card) are all missing.
    present : numpy.ndarray
        bool, the same shape.
    names : list of str
    """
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
def psf_fwhm_arcsec(
    psf_sig1_pix: np.ndarray | float, pixel_scale_arcsec: np.ndarray | float
) -> np.ndarray:
    """Convert PHOT PSF_SIG1 to the PSF's full width at half maximum.

    Parameters
    ----------
    psf_sig1_pix : array-like
        PSF_SIG1 [pixels]: the sigma of a Gaussian with the same effective area.
    pixel_scale_arcsec : float or array-like
        Pixel size [arcsec].

    Returns
    -------
    numpy.ndarray
        FWHM [arcsec].
    """
    return np.asarray(psf_sig1_pix, float) * GAUSS_SIGMA_TO_FWHM * pixel_scale_arcsec


def njy_per_electron(zeropt: np.ndarray | float) -> np.ndarray:
    """Convert PHOT ZEROPT to the flux of one electron.

    Parameters
    ----------
    zeropt : array-like
        AB mag giving 1 electron.

    Returns
    -------
    numpy.ndarray
        Flux [nJy].
    """
    return 10.0 ** (-0.4 * (np.asarray(zeropt, float) - FLUXCAL_ZP))


def sky_noise_njy(
    sky_sig_e: np.ndarray | float,
    zeropt: np.ndarray | float,
    pixel_scale_arcsec: np.ndarray | float,
) -> np.ndarray:
    """Convert PHOT SKY_SIG to sky noise summed over 1 square arcsecond.

    Parameters
    ----------
    sky_sig_e : array-like
        SKY_SIG [electrons per pixel].
    zeropt : array-like
        AB mag giving 1 electron.
    pixel_scale_arcsec : float or array-like
        Pixel size [arcsec].

    Returns
    -------
    numpy.ndarray
        Sky noise [nJy].
    """
    return np.asarray(sky_sig_e, float) * njy_per_electron(zeropt) / pixel_scale_arcsec
