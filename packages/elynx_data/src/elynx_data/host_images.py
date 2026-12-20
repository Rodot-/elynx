"""Host-galaxy reference images, drawn on the fly for any survey.

``elynx add-host-images`` stores, in ``<dataset>/HOSTIMG/``, one sharp HST-resolution picture
("stamp") per host galaxy, plus a few numbers per object: which host, how far to turn the
picture, how much smaller or larger it looks at the object's redshift, and how much brighter or
fainter. This module turns those into the picture a survey would see before the explosion (a
"reference image"):

1. blur the stamp to the survey band's PSF and pixel size (a Gaussian, applied in Fourier
   space; the stamp's own PSF is taken out of the width);
2. turn it and resample it onto the survey's pixels, centred on the object (default) or the
   host;
3. scale it to the host's brightness in that band: its spectrum (``*_HOSTSED.parquet``, made
   with ``hosts: {sed: true}`` or ``elynx add-host-seds``) through the band's filter curve; for
   datasets without spectra, and bands outside them, the host's u..Ks magnitudes read off at
   the band's pivot wavelength;
4. add Gaussian sky noise for a reference image ``extra_depth`` magnitudes deeper than one
   visit (card depth, default +1.25 mag).

Everything runs in PyTorch, on the GPU if you give a CUDA device. The noiseless image is
returned too, as a target.

Colour gradients (``gradients=True``; issue #30): when the dataset has bulge maps
(``elynx add-host-images``, or ``--bulge-only`` for older folders) and host spectra, each band is
the bulge part and the disk part of the picture, each with its own brightness in that band (the
bulge from an old-star spectrum), so redder bands look more concentrated. Each band's total
brightness is the same as without gradients.

:meth:`HostImages.draw_visits` draws one image per observation (issue #30): the host and the
transient with that visit's own blur, sky noise and photon noise, the deeper reference image
and their difference.

Limits (also in ``docs/host_images.md``): without gradients every band has the F814W shape; the
PSF is a Gaussian; the galaxy's own photon noise is left out of reference images; HST stamps
keep the HST noise (about mag 27 deep), also in the "noiseless" image.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from elynx_data.surveycard import SurveyCard

if TYPE_CHECKING:
    import torch

#: Host library magnitude columns and their effective wavelengths [Angstrom].
SED_BANDS = {
    "cfht_u_mag_auto": 3709.0,
    "hsc_g_mag_auto": 4798.0,
    "hsc_r_mag_auto": 6218.0,
    "hsc_i_mag_auto": 7727.0,
    "hsc_z_mag_auto": 8908.0,
    "hsc_y_mag_auto": 9775.0,
    "uvista_y_mag_auto": 10214.0,
    "uvista_j_mag_auto": 12535.0,
    "uvista_h_mag_auto": 16453.0,
    "uvista_ks_mag_auto": 21540.0,
}
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
NJY_ZP = 31.4  # AB magnitude of 1 nJy
FLUXCAL_TO_NJY = 10 ** (0.4 * (NJY_ZP - 27.5))  # PHOT FLUXCAL (zero point 27.5) -> nJy
#: PHOT columns used by :meth:`HostImages.draw_visits`.
VISIT_COLUMNS = (
    "SNID",
    "MJD",
    "BAND",
    "SURVEY",
    "PHOTFLAG",
    "PSF_SIG1",
    "SKY_SIG",
    "ZEROPT",
    "SIM_FLUXCAL_TRUE",
)
SOURCES = ("hst", "sersic")


def band_magnitudes(sed_mags: np.ndarray, dmag: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    """Host magnitudes at some wavelengths.

    Linear in log-wavelength between the host library's bands; flat beyond the bluest and
    reddest band. Bands with no valid magnitude (NaN or <= 0) are skipped.

    Parameters
    ----------
    sed_mags : numpy.ndarray
        (n, 10) host library magnitudes, in the order of :data:`SED_BANDS`.
    dmag : numpy.ndarray
        (n,) shift from the library galaxy to the object's redshift.
    wavelengths : numpy.ndarray
        (m,) wavelengths [Angstrom], e.g. band pivot wavelengths.

    Returns
    -------
    numpy.ndarray
        (n, m) magnitudes; NaN when the host has no valid magnitude at all.
    """
    lw = np.log(np.array(list(SED_BANDS.values())))
    x = np.log(np.asarray(wavelengths, float))
    mags = np.asarray(sed_mags, float)
    out = np.full((len(mags), len(x)), np.nan)
    for i, m in enumerate(mags):
        ok = np.isfinite(m) & (m > 0)
        if ok.any():
            out[i] = np.interp(x, lw[ok], m[ok]) + dmag[i]
    return out


#: Largest share of a band's weight (throughput / wavelength) that may lie outside the host
#: spectra's wavelengths for the band to still use them.
OUTSIDE_TOLERANCE = 0.02


def read_host_spectra(dataset: str | Path) -> tuple[np.ndarray, pd.Series, np.ndarray] | None:
    """All host spectra of a dataset (its ``*/parquet/*_HOSTSED.parquet`` files).

    Parameters
    ----------
    dataset : str or Path
        The dataset folder.

    Returns
    -------
    (wave, snid, fnu) or None
        Observed wavelengths [Angstrom]; object IDs; f_nu [microjansky], float32,
        (n_objects, n_wave), NaN for objects without a host. None if the dataset has no
        host spectra.
    """
    import json

    import pyarrow.parquet as pq

    files = sorted(Path(dataset).glob("*/parquet/*_HOSTSED.parquet"))
    if not files:
        return None
    wave, ids, parts = None, [], []
    for f in files:
        t = pq.read_table(f)
        w = np.asarray(json.loads(t.schema.metadata[b"elynx_hostsed"])["wave_angstrom"], float)
        if wave is None:
            wave = w
        elif not np.array_equal(w, wave):
            raise ValueError(f"{f}: different wavelengths from the other HOSTSED files")
        fnu = np.asarray(t.column("FNU_UJY").combine_chunks().flatten(), np.float32)
        parts.append(fnu.reshape(len(t), len(w)))
        ids.append(t.column("SNID").to_pandas().astype(str))
    assert wave is not None
    return wave, pd.concat(ids, ignore_index=True), np.concatenate(parts)


def spectrum_band_magnitudes(fnu: np.ndarray, wave: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """AB magnitudes of spectra through one filter curve.

    The photon-weighted mean f_nu over the band (integral of f_nu T / lambda over integral of
    T / lambda), with the spectra interpolated in log wavelength onto the curve's wavelengths.

    Parameters
    ----------
    fnu : numpy.ndarray
        (n, n_wave) f_nu [microjansky].
    wave : numpy.ndarray
        (n_wave,) wavelengths [Angstrom], increasing.
    curve : numpy.ndarray
        (m, 2) wavelength [Angstrom] and throughput.

    Returns
    -------
    numpy.ndarray
        (n,) magnitudes; NaN where more than :data:`OUTSIDE_TOLERANCE` of the band lies
        outside ``wave``, the spectrum is missing, or its flux is not positive.
    """
    w, t = np.asarray(curve[:, 0], float), np.clip(np.asarray(curve[:, 1], float), 0, None)
    out = np.full(len(fnu), np.nan)
    if not (t > 0).any():
        return out
    # a band may reach a little past the spectra (e.g. JWST F444W past 5 um): allowed if that
    # part holds less than OUTSIDE_TOLERANCE of the band's weight, which is then left out
    kw = t / w * np.gradient(w)
    inside = (w >= wave[0]) & (w <= wave[-1])
    if kw[~inside].sum() > OUTSIDE_TOLERANCE * kw.sum():
        return out
    use = inside & (t > 0)
    w, t = w[use], t[use]
    lw = np.log(np.asarray(wave, float))
    # interpolation weights: one matrix (m, n_wave), applied to every spectrum at once
    j = np.clip(np.searchsorted(lw, np.log(w)) - 1, 0, len(lw) - 2)
    a = (np.log(w) - lw[j]) / (lw[j + 1] - lw[j])
    k = t / w
    dw = np.gradient(w)
    wk = k * dw / np.sum(k * dw)
    mat = np.zeros((len(w), len(lw)))
    np.add.at(mat, (np.arange(len(w)), j), 1 - a)
    np.add.at(mat, (np.arange(len(w)), j + 1), a)
    f = np.asarray(fnu, float) @ (mat.T @ wk)
    ok = np.isfinite(f) & (f > 0)
    out[ok] = 23.9 - 2.5 * np.log10(f[ok])
    return out


def noise_sigma_per_pixel(depth_mag: float, psf_fwhm: float, pixel_scale: float) -> float:
    """Sky noise per pixel [nJy] that gives a 5-sigma point-source depth.

    Uses the noise-equivalent area of a Gaussian PSF, ``4 pi sigma^2``.

    Parameters
    ----------
    depth_mag : float
        5-sigma point-source depth [AB mag].
    psf_fwhm : float
        PSF FWHM [arcsec].
    pixel_scale : float
        Pixel size [arcsec].

    Returns
    -------
    float
    """
    sig = psf_fwhm * FWHM_TO_SIGMA
    n_eff = 4.0 * math.pi * sig**2 / pixel_scale**2
    return 10 ** (-0.4 * (depth_mag - NJY_ZP)) / (5.0 * math.sqrt(max(n_eff, 1.0)))


def render(
    stamps: torch.Tensor,
    stamp_scale: torch.Tensor,
    ref_psf: torch.Tensor,
    angle_deg: torch.Tensor,
    centre: torch.Tensor,
    out_pixels: int,
    out_scale: torch.Tensor,
    out_psf: torch.Tensor,
    stamp_sum: torch.Tensor,
) -> torch.Tensor:
    """Draw stamps as a survey would see them, with unit total flux.

    All per-object arguments are 1-D tensors of length ``B`` (``centre``: ``(B, 2)``), on the
    same device as ``stamps``.

    Parameters
    ----------
    stamps : torch.Tensor
        (B, N, N) stamps; rows grow to the north, columns to the east.
    stamp_scale : torch.Tensor
        Stamp pixel size on the sky for this object [arcsec].
    ref_psf : torch.Tensor
        FWHM of the blur already in the stamp, at this object's size [arcsec].
    angle_deg : torch.Tensor
        Turn of the galaxy, east toward north [degrees].
    centre : torch.Tensor
        (B, 2) east and north position of the galaxy centre relative to the image centre
        [arcsec].
    out_pixels : int
        Image size in pixels (square).
    out_scale : torch.Tensor
        Survey pixel size [arcsec].
    out_psf : torch.Tensor
        Survey PSF FWHM [arcsec].
    stamp_sum : torch.Tensor
        Sum of the stamp's pixels (its total light, in stamp units).

    Returns
    -------
    torch.Tensor
        (B, out_pixels, out_pixels): the fraction of the galaxy's light in each pixel.
    """
    return render_spectrum(
        stamp_spectrum(stamps),
        stamps.shape[1],
        stamp_scale,
        ref_psf,
        angle_deg,
        centre,
        out_pixels,
        out_scale,
        out_psf,
        stamp_sum,
    )


def stamp_spectrum(stamps: torch.Tensor, pad: int | None = None) -> torch.Tensor:
    """Fourier transform of padded stamps (see :func:`render`).

    Parameters
    ----------
    stamps : torch.Tensor
        (B, N, N).
    pad : int, optional
        Pixels added on each side, so blurred light has room before the image wraps around
        (default N; about 4 blur sigmas is enough).

    Returns
    -------
    torch.Tensor
        (B, P, P // 2 + 1) complex, with P = N + 2 pad.
    """
    import torch
    import torch.nn.functional as tfn

    n = stamps.shape[1]
    pad = n if pad is None else int(pad)
    return torch.fft.rfft2(tfn.pad(stamps.to(torch.float32), (pad, pad, pad, pad)))


def render_spectrum(
    f: torch.Tensor,
    n: int,
    stamp_scale: torch.Tensor,
    ref_psf: torch.Tensor,
    angle_deg: torch.Tensor,
    centre: torch.Tensor,
    out_pixels: int,
    out_scale: torch.Tensor,
    out_psf: torch.Tensor,
    stamp_sum: torch.Tensor,
) -> torch.Tensor:
    """:func:`render`, from :func:`stamp_spectrum` (to draw many bands from one transform).

    Parameters
    ----------
    f : torch.Tensor
        From :func:`stamp_spectrum`.
    n : int
        Stamp size N (unused; the padded size is read from ``f``).
    stamp_scale, ref_psf, angle_deg, centre, out_pixels, out_scale, out_psf, stamp_sum
        As in :func:`render`.

    Returns
    -------
    torch.Tensor
        (B, out_pixels, out_pixels).
    """
    import torch
    import torch.nn.functional as tfn

    dev, dt = f.device, torch.float32
    p_ = f.shape[-2]
    # 1. blur: survey PSF minus the stamp's PSF, plus the pixel's own width
    var = (out_psf**2 - ref_psf**2).clamp(min=0) * FWHM_TO_SIGMA**2 + out_scale**2 / 12.0
    sig_pix = var.sqrt() / stamp_scale  # in stamp pixels
    fy = torch.fft.fftfreq(p_, device=dev)[:, None]
    fx = torch.fft.rfftfreq(p_, device=dev)[None, :]
    k2 = (fx**2 + fy**2)[None]
    s = torch.fft.irfft2(
        f * torch.exp(-2.0 * math.pi**2 * sig_pix[:, None, None] ** 2 * k2), s=(p_, p_)
    )
    # 2. turn and resample onto the survey pixels
    j = torch.arange(out_pixels, device=dev, dtype=dt) - (out_pixels - 1) / 2.0
    u = j[None, None, :] * out_scale[:, None, None] - centre[:, 0, None, None]  # east
    v = j[None, :, None] * out_scale[:, None, None] - centre[:, 1, None, None]  # north
    th = torch.deg2rad(angle_deg)[:, None, None]
    ct, st = torch.cos(th), torch.sin(th)
    c = (p_ - 1) / 2.0  # the stamp centre, in the padded image
    xs = (ct * u + st * v) / stamp_scale[:, None, None] + c
    ys = (-st * u + ct * v) / stamp_scale[:, None, None] + c
    grid = torch.stack([xs / (p_ - 1) * 2 - 1, ys / (p_ - 1) * 2 - 1], dim=-1)
    img = tfn.grid_sample(
        s[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0]
    # 3. surface brightness -> light per survey pixel, as a fraction of the total
    return img * ((out_scale / stamp_scale) ** 2 / stamp_sum)[:, None, None]


def read_visits(
    dataset: str | Path,
    survey: str,
    snids: Sequence | None = None,
    classes: Sequence[str] | None = None,
    max_per_object: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """One survey's observations of some objects, from a dataset's PHOT files.

    Parameters
    ----------
    dataset : str or Path
        The dataset folder.
    survey : str
        Survey label as in PHOT ``SURVEY`` (e.g. ``LSST``).
    snids : sequence, optional
        Only these objects (default: all).
    classes : sequence of str, optional
        Only these classes (folder names end in ``_<class>``; default: all).
    max_per_object : int, optional
        Keep at most this many visits per object: the one where the transient is brightest,
        plus others picked at random (``seed``). Default: all.
    seed : int, default 0

    Returns
    -------
    pandas.DataFrame
        :data:`VISIT_COLUMNS` plus ``CLASS``, sorted by object and time.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    folders = sorted(p.parent for p in Path(dataset).glob("*/parquet"))
    if classes is not None:
        want = set(classes)
        folders = [f for f in folders if f.name.rsplit("_", 1)[-1] in want or f.name in want]
    ids = None if snids is None else pa.array([str(x) for x in snids])
    parts = []
    for folder in folders:
        for f in sorted((folder / "parquet").glob("*_PHOT.parquet")):
            t = pq.read_table(f, columns=list(VISIT_COLUMNS))
            keep = pc.equal(pc.utf8_trim_whitespace(t.column("SURVEY").cast(pa.string())), survey)
            if ids is not None:
                keep = pc.and_(keep, pc.is_in(t.column("SNID").cast(pa.string()), value_set=ids))
            t = t.filter(keep)
            if len(t):
                d = t.to_pandas()
                d["CLASS"] = folder.name.split("_")[-1] if "_" in folder.name else folder.name
                parts.append(d)
    if not parts:
        return pd.DataFrame(columns=[*VISIT_COLUMNS, "CLASS"])
    v = pd.concat(parts, ignore_index=True)
    v["SNID"] = v.SNID.astype(str)
    v["BAND"] = v.BAND.astype(str).str.strip()
    v = v.sort_values(["SNID", "MJD"], kind="stable").reset_index(drop=True)
    if max_per_object is not None:
        rng = np.random.default_rng(seed)
        r = rng.random(len(v))
        peak = v.groupby("SNID").SIM_FLUXCAL_TRUE.transform("max").to_numpy()
        # brightest visit first (key -1), then random order
        key = np.where(v.SIM_FLUXCAL_TRUE.to_numpy() >= peak, -1.0, r)
        order = np.lexsort((key, v.SNID.to_numpy()))
        rank = pd.Series(key[order]).groupby(v.SNID.to_numpy()[order]).cumcount().to_numpy()
        pick = np.sort(order[rank < int(max_per_object)])
        v = v.iloc[pick].reset_index(drop=True)
    return v


def point_source(sigma_pix: torch.Tensor, centre: torch.Tensor, pixels: int) -> torch.Tensor:
    """A Gaussian point source of unit flux, integrated over each pixel.

    Parameters
    ----------
    sigma_pix : torch.Tensor
        (B,) PSF sigma [pixels].
    centre : torch.Tensor
        (B, 2) column and row of the source.
    pixels : int
        Image size.

    Returns
    -------
    torch.Tensor
        (B, pixels, pixels).
    """
    import torch

    edges = torch.arange(pixels + 1, device=sigma_pix.device, dtype=torch.float32) - 0.5
    s = (sigma_pix * math.sqrt(2.0)).clamp(min=1e-3)[:, None]

    def cdf(c):
        return 0.5 * torch.diff(torch.erf((edges[None, :] - c[:, None]) / s), dim=1)

    return cdf(centre[:, 1])[:, :, None] * cdf(centre[:, 0])[:, None, :]


class HostImages:
    """The ``HOSTIMG`` folder of a dataset.

    Parameters
    ----------
    path : str or Path
        A dataset folder or its ``HOSTIMG`` folder.

    Attributes
    ----------
    hosts, objects : pandas.DataFrame
        ``hosts.parquet`` and ``objects.parquet``.
    stamps : dict of str to numpy.ndarray
        ``hst`` and ``sersic`` stamps, memory-mapped (read from disk as needed).
    """

    def __init__(self, path: str | Path):
        p = Path(path)
        if (p / "HOSTIMG").is_dir():
            p = p / "HOSTIMG"
        if not (p / "objects.parquet").exists():
            raise FileNotFoundError(f"no host images in {path}; run `elynx add-host-images`")
        self.path = p
        self.hosts = pd.read_parquet(p / "hosts.parquet")
        self.objects = pd.read_parquet(p / "objects.parquet")
        self.stamps = {k: np.load(p / f"stamps_{k}.npy", mmap_mode="r") for k in SOURCES}
        self._key = pd.Series(
            np.arange(len(self.objects)), index=self.objects.SNID.astype(str).to_numpy()
        )
        o, h = self.objects, self.hosts
        self._o = {
            c: o[c].to_numpy(np.float64)
            for c in ("SCALE", "DMAG", "OFFSET_EAST", "OFFSET_NORTH", "ANGLE_DEG")
        }
        self._o["HOST_INDEX"] = o.HOST_INDEX.to_numpy(np.int64)
        self._h = {
            c: h[c].to_numpy(np.float64)
            for c in (
                "PIXEL_SCALE_ARCSEC",
                "REF_PSF_FWHM_ARCSEC",
                "STAMP_SUM_HST",
                "STAMP_SUM_SERSIC",
            )
        }
        self._sed = h[list(SED_BANDS)].to_numpy(np.float64)
        self._spec: tuple | None = None  # host spectra per object row, read when first needed
        self._spec_mags: dict = {}
        self._has_spec: bool | None = None
        self._on_device: dict = {}
        self._real: dict = {}
        # colour gradients (issue #30): bulge maps, per-host sums and per-object bulge spectra
        self.bulge_share: np.ndarray | None = None
        self._bulge: dict | None = None
        self._bulge_sed: np.ndarray | None = None
        self._bulge_wave: np.ndarray | None = None
        self._bulge_mags: dict = {}
        if (p / "BULGE.json").exists():
            import json

            info = json.loads((p / "BULGE.json").read_text())
            self.bulge_share = np.load(p / "bulge_share.npy", mmap_mode="r")
            b = pd.read_parquet(p / "bulge.parquet")
            self._bulge = {
                c: b[c].to_numpy(np.float64) for c in ("BULGE_SUM_HST", "BULGE_SUM_SERSIC")
            }
            self._bulge["HAS_BULGE"] = b.HAS_BULGE.to_numpy(bool)
            if (p / "bulge_sed.npy").exists() and info.get("wave_angstrom"):
                self._bulge_sed = np.load(p / "bulge_sed.npy", mmap_mode="r")
                self._bulge_wave = np.asarray(info["wave_angstrom"], float)

    @property
    def real_sources(self) -> list[str]:
        """Real survey images available (``elynx add-real-host-images``), e.g. ``sdss``."""
        return sorted(f.stem[len("real_") :] for f in self.path.glob("real_*.json"))

    def real_info(self, source: str) -> dict:
        """What ``real_<source>.json`` says: bands, pivot wavelengths, pixel size, credit.

        Parameters
        ----------
        source : str

        Returns
        -------
        dict
        """
        return dict(self._load_real(source)["meta"])

    def _load_real(self, source: str) -> dict:
        if source not in self._real:
            f = self.path / f"real_{source}.json"
            if not f.exists():
                raise FileNotFoundError(
                    f"no real {source} images in {self.path}; run `elynx add-real-host-images`"
                )
            import json

            meta = json.loads(f.read_text())
            t = pd.read_parquet(self.path / f"real_{source}.parquet")
            n, nb = len(self.hosts), len(meta["bands"])

            def grid(col: str, dtype: Any = np.float64) -> np.ndarray:
                return t[col].to_numpy(dtype).reshape(nb, n).T

            self._real[source] = {
                "meta": meta,
                "stamps": np.load(self.path / f"real_{source}.npy", mmap_mode="r"),
                "masks": np.load(self.path / f"real_{source}.mask.npy", mmap_mode="r"),
                "peak": grid("PEAK_NJY"),
                "sigma": grid("SIGMA_NJY"),
                "psf": grid("PSF_FWHM_ARCSEC"),
                "cx": grid("CENTRE_X"),
                "cy": grid("CENTRE_Y"),
                "has": grid("HAS_IMAGE", bool),
            }
        return self._real[source]

    def draw_real(
        self,
        rows: Sequence[int] | np.ndarray,
        source: str,
        bands: list[str] | None = None,
        pixels: int | None = None,
        centre: str = "object",
        brightness: bool = True,
        device: str | torch.device | None = None,
    ) -> dict:
        """Real survey stamps of the objects' hosts (no resampling, real noise and neighbours).

        The stamp shows the host as that survey saw it. With ``brightness`` it is scaled by
        ``10**(-0.4 DMAG)``, the object's host brightness against the catalogue's; its size is
        not changed (``scale_ok`` marks the 98% of objects within 10% of the catalogue size).

        Parameters
        ----------
        rows : array-like of int
            Rows of :attr:`objects` (-1: no host, empty image).
        source : str
            One of :attr:`real_sources`.
        bands : list of str, optional
            Default: all of the source's bands.
        pixels : int, optional
            Output size (default: the stored stamp size).
        centre : {"object", "host"}, default "object"
            Put the object (nearest pixel) or the host in the middle.
        brightness : bool, default True
        device : torch.device or str, optional

        Returns
        -------
        dict
            ``image`` (N, bands, pixels, pixels) nJy per pixel; ``bad`` (same shape, bool; also
            outside the stored stamp); ``has_image`` (N, bands); ``noise_sigma`` and
            ``psf_fwhm`` (N, bands); ``object_pixel`` (N, bands, 2) column (east) and row
            (north) of the object; ``scale_ok`` (N,); ``bands``; ``pixel_scale``.
        """
        import torch

        r = self._load_real(source)
        meta = r["meta"]
        names = list(meta["bands"])
        bands = list(bands or names)
        bi = np.array([names.index(b) for b in bands])
        p0 = int(meta["pixels"])
        p = int(pixels or p0)
        pix = float(meta["pixel_scale_arcsec"])
        rows = np.asarray(rows, np.int64)
        n, nb = len(rows), len(bi)
        ok = rows >= 0
        rr = np.clip(rows, 0, None)
        hi = np.where(ok, self._o["HOST_INDEX"][rr], -1)
        ok &= hi >= 0
        hh = np.clip(hi, 0, None)
        has = r["has"][hh][:, bi] & ok[:, None]
        dmag = np.nan_to_num(self._o["DMAG"][rr]) if brightness else np.zeros(n)
        f = np.where(ok, 10 ** (-0.4 * dmag), 0.0)
        sc = np.where(ok, self._o["SCALE"][rr], 1.0)
        cx, cy = r["cx"][hh][:, bi], r["cy"][hh][:, bi]
        ox = cx + np.nan_to_num(self._o["OFFSET_EAST"][rr])[:, None] / sc[:, None] / pix
        oy = cy + np.nan_to_num(self._o["OFFSET_NORTH"][rr])[:, None] / sc[:, None] / pix
        ax, ay = (ox, oy) if centre == "object" else (cx, cy)
        ax, ay = np.nan_to_num(ax, nan=p0 / 2), np.nan_to_num(ay, nan=p0 / 2)
        c0x = np.clip(np.rint(ax).astype(int) - p // 2, -p, p0)
        c0y = np.clip(np.rint(ay).astype(int) - p // 2, -p, p0)
        ii = c0y[..., None] + np.arange(p)  # (n, nb, p) rows of the stored stamp
        jj = c0x[..., None] + np.arange(p)
        inside = ((ii >= 0) & (ii < p0))[..., :, None] & ((jj >= 0) & (jj < p0))[..., None, :]
        ic, jc = np.clip(ii, 0, p0 - 1), np.clip(jj, 0, p0 - 1)
        img = np.zeros((n, nb, p, p), np.float32)
        bd = np.ones((n, nb, p, p), bool)
        u = np.unique(hh[ok])
        if len(u):
            # read each host's stamps once, from disk, nJy per pixel
            st = np.asarray(r["stamps"][u])[:, bi]
            mk = np.unpackbits(np.asarray(r["masks"][u])[:, bi], axis=-1)[..., : p0 * p0]
            mk = mk.reshape(len(u), nb, p0, p0).astype(bool)
            k = np.flatnonzero(ok)
            loc = np.searchsorted(u, hh[k])[:, None, None, None]
            bj = np.arange(nb)[None, :, None, None]
            sel_i, sel_j = ic[k][..., :, None], jc[k][..., None, :]
            gain = (r["peak"][hh[k]][:, bi] * f[k, None]).astype(np.float32)
            inn = inside[k]
            img[k] = (
                np.where(inn, st[loc, bj, sel_i, sel_j].astype(np.float32), 0.0)
                * gain[:, :, None, None]
            )
            bd[k] = ~inn | mk[loc, bj, sel_i, sel_j] | ~has[k][:, :, None, None]
        out_pix = np.stack([ox - c0x, oy - c0y], -1)

        def t(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.ascontiguousarray(a), device=device)

        return {
            "image": t(img),
            "bad": t(bd),
            "has_image": t(has),
            "noise_sigma": t((r["sigma"][hh][:, bi] * f[:, None]).astype(np.float32)),
            "psf_fwhm": t(r["psf"][hh][:, bi].astype(np.float32)),
            "object_pixel": t(out_pix.astype(np.float32)),
            "scale_ok": t(ok & (np.abs(sc - 1) <= 0.1)),
            "bands": bands,
            "pixel_scale": pix,
        }

    def to(self, device: str | torch.device, source: str = "hst") -> HostImages:
        """Keep one kind of stamp in memory on a device (2 GB for TRAIN_03), for speed.

        Parameters
        ----------
        device : torch.device or str
        source : {"hst", "sersic"}, default "hst"

        Returns
        -------
        HostImages
            Itself.
        """
        import torch

        self._on_device[source] = torch.from_numpy(np.array(self.stamps[source])).to(device)
        return self

    def rows(self, snids: Sequence | np.ndarray) -> np.ndarray:
        """Rows of :attr:`objects` for some objects (-1 when unknown).

        Parameters
        ----------
        snids : array-like
            SNIDs (unique within a dataset).

        Returns
        -------
        numpy.ndarray
        """
        idx = np.asarray(snids).astype(str)
        return self._key.reindex(idx).fillna(-1).to_numpy(np.int64)

    def groups(self, rows: np.ndarray, by: str = "galaxy") -> np.ndarray:
        """Group labels for splits that keep each galaxy in one part.

        Parameters
        ----------
        rows : numpy.ndarray
            Rows of :attr:`objects`.
        by : {"galaxy", "host"}, default "galaxy"
            ``host``: the host galaxy; ``galaxy``: the HST picture used (a look-alike may be
            shared by several hosts), so no picture appears in two parts.

        Returns
        -------
        numpy.ndarray
            One integer per row; -1 for objects without a host.
        """
        rows = np.asarray(rows, np.int64)
        h = np.where(rows >= 0, self.objects.HOST_INDEX.to_numpy()[np.clip(rows, 0, None)], -1)
        if by == "host":
            return np.where(h >= 0, h, -1)
        g = self.hosts.GALSIM_INDEX.to_numpy()
        return np.where(h >= 0, g[np.clip(h, 0, None)], -1)

    @property
    def has_gradients(self) -> bool:
        """Whether colour gradients can be drawn (bulge maps and bulge spectra are present)."""
        return self._bulge_sed is not None

    def _bulge_fraction(self, card: SurveyCard, band: str, host_mag: np.ndarray) -> np.ndarray:
        """Each object's bulge share of the host light in one band (NaN: unknown)."""
        key = (card.survey, band)
        if key not in self._bulge_mags:
            assert self._bulge_sed is not None and self._bulge_wave is not None
            self._bulge_mags[key] = spectrum_band_magnitudes(
                np.asarray(self._bulge_sed), self._bulge_wave, card.curves[band]
            )
        mb = self._bulge_mags[key]
        with np.errstate(invalid="ignore", over="ignore"):
            f = 10 ** (-0.4 * (mb - host_mag))
        # an old-star bulge can outshine a blue host in the infrared: cap at the whole galaxy
        return np.where(np.isfinite(f), np.clip(f, 0.0, 1.0), np.nan)

    @property
    def has_spectra(self) -> bool:
        """Whether the dataset has host spectra (``*_HOSTSED.parquet`` files)."""
        if self._has_spec is None:
            self._has_spec = any(self.path.parent.glob("*/parquet/*_HOSTSED.parquet"))
        return self._has_spec

    def _spectrum_mags(self, card: SurveyCard, band: str) -> np.ndarray:
        """Each object's host magnitude in one band from its spectrum (NaN: none)."""
        key = (card.survey, band)
        if key not in self._spec_mags:
            if self._spec is None:
                got = read_host_spectra(self.path.parent)
                if got is None:
                    raise FileNotFoundError(
                        f"{self.path.parent} has no host spectra; run `elynx add-host-seds`"
                    )
                wave, snid, fnu = got
                pos = pd.Series(np.arange(len(snid)), index=snid.to_numpy())
                row = pos.reindex(self.objects.SNID.astype(str).to_numpy()).to_numpy()
                ok = np.isfinite(row)
                spec = np.full((len(self.objects), len(wave)), np.nan, np.float32)
                spec[ok] = fnu[row[ok].astype(np.int64)]
                self._spec = (wave, spec)
            wave, spec = self._spec
            mags = spectrum_band_magnitudes(spec, wave, card.curves[band])
            if not np.isfinite(mags).any():
                warnings.warn(
                    f"{card.survey} {band}: outside the host spectra "
                    f"({wave[0]:.0f}-{wave[-1]:.0f} A); using the catalogue magnitudes",
                    stacklevel=3,
                )
            self._spec_mags[key] = mags
        return self._spec_mags[key]

    def draw(
        self,
        rows: Sequence[int] | np.ndarray,
        card: SurveyCard | str,
        bands: list[str] | None = None,
        pixels: int = 64,
        source: str = "hst",
        centre: str = "object",
        extra_depth: float = 1.25,
        noise: bool = True,
        device: str | torch.device | None = None,
        generator: torch.Generator | None = None,
        band_flux: str = "auto",
        gradients: bool = False,
    ) -> dict:
        """Reference images of some objects' hosts, as a survey would see them.

        Parameters
        ----------
        rows : array-like
            Rows of :attr:`objects` (see :meth:`rows`); -1 gives an empty image.
        card : SurveyCard or str
            The survey (a card, or a built-in card's label).
        bands : list of str, optional
            Bands to draw (default: all the card's bands).
        pixels : int, default 64
            Image size in survey pixels.
        source : {"hst", "sersic"}, default "hst"
            Real HST pictures, or the smooth models.
        centre : {"object", "host"}, default "object"
            Put the object (the transient's position) or the galaxy centre in the middle.
        extra_depth : float, default 1.25
            How much deeper than one visit the reference image is [mag].
        noise : bool, default True
            Add sky noise to ``image`` (``noiseless`` is always returned).
        device : torch.device or str, optional
        generator : torch.Generator, optional
            For the noise.
        band_flux : {"auto", "spectrum", "catalogue"}, default "auto"
            The host's brightness in each band: its spectrum through the band's filter curve
            (``"spectrum"``), or its u..Ks catalogue magnitudes read off at the band's pivot
            wavelength (``"catalogue"``). ``"auto"``: the spectrum when the dataset has host
            spectra. Bands outside the spectra (1000 A to 5 um) and objects without one use
            the catalogue magnitudes.
        gradients : bool, default False
            Colour gradients: the bulge and disk parts of the picture, each with its own
            brightness in the band (needs bulge maps and host spectra; see
            :attr:`has_gradients`). Objects without a usable bulge fit, and bands outside the
            host spectra, have none. Each band's total brightness is unchanged.

        Returns
        -------
        dict
            ``image`` and ``noiseless``: (B, n_bands, pixels, pixels) float32 tensors [nJy per
            pixel]; ``has_host`` (B,) bool; ``noise_sigma`` (n_bands,) [nJy per pixel];
            ``object_pixel`` (B, 2) column and row of the object in the image; ``bands``;
            ``bulge_fraction`` (B, n_bands) the bulge's share of each band's light (zeros
            without gradients).
        """
        card = SurveyCard.load(card) if isinstance(card, str) else card
        out = self.draw_surveys(
            rows,
            {card.survey: (card, list(bands or card.bands))},
            pixels=pixels,
            source=source,
            centre=centre,
            extra_depth=extra_depth,
            noise=noise,
            device=device,
            generator=generator,
            band_flux=band_flux,
            gradients=gradients,
        )
        return out[card.survey]

    def draw_surveys(
        self,
        rows: Sequence[int] | np.ndarray,
        surveys: dict,
        pixels: int = 64,
        source: str = "hst",
        centre: str = "object",
        extra_depth: float = 1.25,
        noise: bool = True,
        device: str | torch.device | None = None,
        generator: torch.Generator | None = None,
        band_flux: str = "auto",
        gradients: bool = False,
        psf_per_row: dict | None = None,
    ) -> dict:
        """:meth:`draw` for several surveys at once (each stamp is transformed only once).

        Parameters
        ----------
        rows : array-like
        surveys : dict
            Label -> (SurveyCard, list of bands).
        pixels, source, centre, extra_depth, noise, device, generator, band_flux, gradients
            As in :meth:`draw`.
        psf_per_row : dict, optional
            Label -> (B, n_bands) PSF FWHM [arcsec] per row, replacing the card's (used by
            :meth:`draw_visits`).

        Returns
        -------
        dict
            Label -> the dict :meth:`draw` returns.
        """
        import torch

        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        if centre not in ("object", "host"):
            raise ValueError("centre must be 'object' or 'host'")
        if band_flux not in ("auto", "spectrum", "catalogue"):
            raise ValueError("band_flux must be 'auto', 'spectrum' or 'catalogue'")
        use_spec = band_flux == "spectrum" or (band_flux == "auto" and self.has_spectra)
        if gradients and not self.has_gradients:
            raise ValueError(
                "no colour gradients in this dataset: run `elynx add-host-images --bulge-only` "
                "(needs host spectra, from `elynx add-host-seds`)"
            )
        if gradients and not use_spec:
            raise ValueError("gradients need the host spectra (band_flux 'auto' or 'spectrum')")
        rows = np.asarray(rows, np.int64)
        has = rows >= 0
        r = np.clip(rows, 0, None)
        ob, hb = self._o, self._h
        h_idx = np.where(has, ob["HOST_INDEX"][r], -1)
        has &= h_idx >= 0
        hh = np.clip(h_idx, 0, None)
        k = np.where(has, ob["SCALE"][r], 1.0)
        dev = torch.device(device) if device is not None else torch.device("cpu")

        def t(a):
            return torch.as_tensor(np.asarray(a, np.float32), device=dev)

        if source in self._on_device and self._on_device[source].device == dev:
            st = self._on_device[source][torch.as_tensor(hh, device=dev)]
        else:
            st = torch.as_tensor(np.asarray(self.stamps[source][hh]), device=dev)
        n = st.shape[1]
        spectra: dict = {}
        scale_np = hb["PIXEL_SCALE_ARCSEC"][hh] * k
        ref_np = hb["REF_PSF_FWHM_ARCSEC"][hh] * k
        stamp_sum = hb[f"STAMP_SUM_{source.upper()}"][hh]
        # the picture in parts, each drawn with unit total light: the whole galaxy, or (with
        # gradients) its bulge and disk parts
        if gradients:
            assert self.bulge_share is not None and self._bulge is not None
            has_b = self._bulge["HAS_BULGE"][hh] & has
            sh = torch.as_tensor(np.asarray(self.bulge_share[hh]), device=dev).to(torch.float32)
            stf = st.to(torch.float32)
            b_sum = np.where(has_b, self._bulge[f"BULGE_SUM_{source.upper()}"][hh], 0.0)
            parts = {
                "bulge": (stf * sh, t(np.where(b_sum > 0, b_sum, 1.0))),
                "disk": (
                    stf * (1.0 - sh),
                    t(np.where(stamp_sum - b_sum > 0, stamp_sum - b_sum, 1.0)),
                ),
            }
        else:
            has_b = np.zeros(len(rows), bool)
            b_sum = np.zeros(len(rows))
            parts = {"all": (st, t(stamp_sum))}
        f0 = np.where(
            has_b & (stamp_sum > 0), b_sum / np.where(stamp_sum > 0, stamp_sum, 1.0), 0.0
        )

        def spectrum(part: str, sel: np.ndarray, b: int, sig_max: float):
            # stamps of `sel`, summed in b x b blocks, padded by 5 blur sigmas (in steps of 8
            # pixels) so no light wraps around; reused by bands that need the same
            pad = int(8 * math.ceil(max(5.0 * sig_max, 1.0) / 8))
            key = (part, b, pad, sel.tobytes())
            if key not in spectra:
                x = parts[part][0][torch.as_tensor(sel, device=dev)].to(torch.float32)
                if b > 1:
                    x = torch.nn.functional.avg_pool2d(x[:, None], b)[:, 0] * (b * b)
                spectra[key] = stamp_spectrum(x, pad)
            return spectra[key]

        off = np.c_[ob["OFFSET_EAST"][r], ob["OFFSET_NORTH"][r]]
        off = np.where(has[:, None], off, 0.0)
        cen = t(-off if centre == "object" else np.zeros_like(off))
        ang = t(np.where(has, ob["ANGLE_DEG"][r], 0.0))
        dmag = np.where(has, ob["DMAG"][r], 0.0)
        nobj = len(rows)
        result = {}
        for label, (card, bands) in surveys.items():
            piv = np.array([card.curve_summary(b)["pivot_A"] for b in bands])
            mags = band_magnitudes(self._sed[hh], dmag, piv)
            # bulge share per band; where unknown (no bulge spectrum, band outside the spectra)
            # the picture's own share, which gives back the plain F814W-shaped picture
            bfrac = np.repeat(f0[:, None], len(bands), axis=1)
            if use_spec:
                for bi, b in enumerate(bands):
                    sm = self._spectrum_mags(card, b)[r]
                    mags[:, bi] = np.where(np.isfinite(sm), sm, mags[:, bi])
                    if gradients:
                        bf = self._bulge_fraction(card, b, self._spectrum_mags(card, b))[r]
                        ok = has_b & np.isfinite(sm) & np.isfinite(bf)
                        bfrac[:, bi] = np.where(ok, bf, f0)
            flux = np.where(has[:, None] & np.isfinite(mags), 10 ** (-0.4 * (mags - NJY_ZP)), 0.0)
            weights = (
                {"bulge": bfrac, "disk": 1.0 - bfrac}
                if gradients
                else {"all": np.ones_like(bfrac)}
            )
            row_psf = None if psf_per_row is None else np.asarray(psf_per_row[label], float)
            imgs, sigmas, pix0 = [], [], None
            for bi, b in enumerate(bands):
                psf = card.band_value(b, "psf_fwhm_arcsec")
                pix = card.band_value(b, "pixel_scale_arcsec")
                depth = card.band_value(b, "depth_5sigma_mag")
                if psf is None or pix is None or depth is None:
                    raise ValueError(
                        f"{card.survey} {b}: the card needs psf, pixel scale and depth"
                    )
                pix0 = pix if pix0 is None else pix0
                psf_r = np.full(nobj, float(psf)) if row_psf is None else row_psf[:, bi]
                # blur still to add, in stamp pixels; where it is wide, sum the stamp in
                # blocks first (2, 4 or 8 pixels) - much faster, and the block's own width is
                # taken out of the blur
                var = np.clip(psf_r**2 - ref_np**2, 0, None) * FWHM_TO_SIGMA**2 + pix**2 / 12
                sig = np.sqrt(var) / scale_np
                # blocks stay under an eighth of the blur sigma and a quarter of a survey pixel,
                # so resampling keeps the total light (to about 0.05%)
                lim = np.minimum(sig / 8.0, pix / (4.0 * scale_np))
                blk = np.clip(2 ** np.floor(np.log2(np.maximum(lim, 1.0))), 1, 8)
                im = torch.zeros((nobj, pixels, pixels), device=dev)
                for blk_b in np.unique(blk).astype(int):
                    sel = np.flatnonzero(blk == blk_b)
                    # FWHM of a b-pixel box, as a Gaussian of the same variance
                    box = blk_b * scale_np[sel] / math.sqrt(12.0) / FWHM_TO_SIGMA
                    ix = torch.as_tensor(sel, device=dev)
                    for part, wt in weights.items():
                        w_sel = wt[sel, bi]
                        if part != "all" and not (w_sel > 0).any():
                            continue
                        im[ix] += t(w_sel)[:, None, None] * render_spectrum(
                            spectrum(part, sel, blk_b, float(sig[sel].max()) / blk_b),
                            n // blk_b,
                            t(scale_np[sel] * blk_b),
                            t(np.sqrt(ref_np[sel] ** 2 + box**2)),
                            ang[ix],
                            cen[ix],
                            pixels,
                            t(np.full(len(sel), pix)),
                            t(psf_r[sel]),
                            parts[part][1][ix],
                        )
                imgs.append(im * t(flux[:, bi])[:, None, None])
                sigmas.append(noise_sigma_per_pixel(depth + extra_depth, psf, pix))
            clean = torch.stack(imgs, dim=1)
            sig = torch.tensor(sigmas, dtype=torch.float32, device=dev)
            noisy = clean
            if noise:
                eps = torch.randn(clean.shape, generator=generator, device=dev)
                noisy = clean + eps * sig[None, :, None, None]
            c0 = (pixels - 1) / 2.0
            shift = np.zeros_like(off) if centre == "object" else off / float(pix0 or 1.0)
            result[label] = {
                "image": noisy,
                "noiseless": clean,
                "has_host": torch.as_tensor(has, device=dev),
                "noise_sigma": sig,
                "object_pixel": t(c0 + shift),
                "bands": list(bands),
                "bulge_fraction": t(bfrac),
            }
        return result

    def draw_visits(
        self,
        visits: pd.DataFrame,
        card: SurveyCard | str,
        pixels: int = 64,
        source: str = "hst",
        extra_depth: float = 1.25,
        noise: bool = True,
        gradients: bool = False,
        band_flux: str = "auto",
        device: str | torch.device | None = None,
        generator: torch.Generator | None = None,
    ) -> dict:
        """One image per observation: the host and the transient, as that visit saw them.

        For each row of ``visits`` (PHOT rows of one survey, e.g. from :func:`read_visits`):

        * **science image:** the host drawn with that visit's own PSF (``PSF_SIG1``), plus the
          transient as a point source at its noiseless flux (``SIM_FLUXCAL_TRUE``), plus noise:
          the visit's sky noise (``SKY_SIG``) and the photon noise of the galaxy and transient
          (electrons from ``ZEROPT``);
        * **reference image:** the host before the explosion, as :meth:`draw` (card PSF, sky noise
          ``extra_depth`` magnitudes deeper than one visit);
        * **difference:** science minus reference (no PSF matching; the noiseless difference is
          the transient alone only when the two PSFs are equal).

        Images are centred on the object.

        Parameters
        ----------
        visits : pandas.DataFrame
            ``SNID``, ``BAND``, ``PSF_SIG1``, ``SKY_SIG``, ``ZEROPT`` and ``SIM_FLUXCAL_TRUE``
            (others, such as ``MJD``, are passed through).
        card : SurveyCard or str
            The survey (its bands and pixel sizes).
        pixels, source, extra_depth, noise, gradients, band_flux, device, generator
            As in :meth:`draw`.

        Returns
        -------
        dict
            ``science``, ``reference``, ``difference`` and their ``*_noiseless`` versions:
            (B, pixels, pixels) float32 tensors [nJy per pixel], rows as ``visits``
            (``difference_noiseless`` is the noiseless science minus the noiseless reference);
            ``transient`` (B, pixels, pixels), the point source alone; ``sky_sigma`` (B,) [nJy
            per pixel]; ``psf_fwhm`` (B,) [arcsec]; ``has_host`` (B,) bool; ``object_pixel``
            (2,) column and row of the object; ``visits``, the input rows.
        """
        import torch

        from elynx_data.surveycard import GAUSS_SIGMA_TO_FWHM, njy_per_electron

        card = SurveyCard.load(card) if isinstance(card, str) else card
        v = visits.reset_index(drop=True)
        missing = [c for c in ("SNID", "BAND", "PSF_SIG1", "SKY_SIG", "ZEROPT", "SIM_FLUXCAL_TRUE")
                   if c not in v]  # fmt: skip
        if missing:
            raise ValueError(f"visits needs the PHOT columns {missing}")
        dev = torch.device(device) if device is not None else torch.device("cpu")
        nb = len(v)
        bands = v.BAND.astype(str).str.strip().to_numpy()
        unknown = sorted(set(bands) - set(card.bands))
        if unknown:
            raise ValueError(f"{card.survey} has no bands {unknown}")
        rows = self.rows(v.SNID.astype(str).to_numpy())
        out: dict[str, Any] = {
            k: torch.zeros((nb, pixels, pixels), device=dev)
            for k in ("science_noiseless", "reference", "reference_noiseless", "transient")
        }
        has_host = torch.zeros(nb, dtype=torch.bool, device=dev)
        psf_all = np.zeros(nb)
        for band in np.unique(bands):
            sel = np.flatnonzero(bands == band)
            pix = card.band_value(band, "pixel_scale_arcsec")
            if pix is None:
                raise ValueError(f"{card.survey} {band}: the card needs a pixel scale")
            psf = np.asarray(v.PSF_SIG1.to_numpy(float)[sel] * GAUSS_SIGMA_TO_FWHM * pix)
            psf_all[sel] = psf
            common: dict[str, Any] = {"pixels": pixels, "source": source, "centre": "object",
                                      "gradients": gradients, "band_flux": band_flux,
                                      "device": dev}  # fmt: skip
            sci = self.draw_surveys(
                rows[sel], {"s": (card, [band])}, noise=False,
                psf_per_row={"s": psf[:, None]}, **common,
            )["s"]  # fmt: skip
            ref = self.draw_surveys(
                rows[sel], {"s": (card, [band])}, noise=noise, extra_depth=extra_depth,
                generator=generator, **common,
            )["s"]  # fmt: skip
            ix = torch.as_tensor(sel, device=dev)
            out["science_noiseless"][ix] = sci["noiseless"][:, 0]
            out["reference"][ix] = ref["image"][:, 0]
            out["reference_noiseless"][ix] = ref["noiseless"][:, 0]
            has_host[ix] = sci["has_host"]
        c0 = (pixels - 1) / 2.0
        pix_v = np.array([card.band_value(b, "pixel_scale_arcsec") for b in bands], float)
        sig_pix = torch.as_tensor(psf_all / GAUSS_SIGMA_TO_FWHM / pix_v, dtype=torch.float32,
                                  device=dev)  # fmt: skip
        flux = np.nan_to_num(v.SIM_FLUXCAL_TRUE.to_numpy(float)) * FLUXCAL_TO_NJY
        cen = torch.full((nb, 2), c0, device=dev)
        out["transient"] = (
            point_source(sig_pix, cen, pixels)
            * torch.as_tensor(flux, dtype=torch.float32, device=dev)[:, None, None]
        )
        clean = out["science_noiseless"] + out["transient"]
        out["science_noiseless"] = clean
        e_njy = torch.as_tensor(njy_per_electron(v.ZEROPT.to_numpy(float)), dtype=torch.float32,
                                device=dev)  # fmt: skip
        sky = (
            torch.as_tensor(v.SKY_SIG.to_numpy(float).copy(), dtype=torch.float32, device=dev)
            * e_njy
        )
        if noise:
            var = sky[:, None, None] ** 2 + clean.clamp(min=0) * e_njy[:, None, None]
            eps = torch.randn(clean.shape, generator=generator, device=dev)
            out["science"] = clean + eps * var.sqrt()
        else:
            out["science"] = clean.clone()
        out["difference"] = out["science"] - out["reference"]
        out["difference_noiseless"] = clean - out["reference_noiseless"]
        out.update(
            sky_sigma=sky,
            psf_fwhm=torch.as_tensor(psf_all, dtype=torch.float32, device=dev),
            has_host=has_host,
            object_pixel=torch.tensor([c0, c0], device=dev),
            visits=v,
        )
        return out


def write_visit_stamps(
    dataset: str | Path,
    survey: str,
    out: str | Path,
    snids: Sequence | None = None,
    classes: Sequence[str] | None = None,
    max_objects: int | None = None,
    visits: int | None = None,
    pixels: int = 64,
    source: str = "hst",
    gradients: bool = False,
    seed: int = 0,
    device: str | None = None,
    overwrite: bool = False,
    progress: Any = None,
) -> dict:
    """Write per-visit images of chosen objects to FITS files, one file per object.

    Each file, ``<SNID>_<SURVEY>.fits``, holds image cubes (one plane per visit, in time
    order) ``SCIENCE``, ``REFERENCE``, ``DIFFERENCE`` and their noiseless versions
    ``*_TRUE`` [nJy per pixel], and a ``VISITS`` table (MJD, band, PHOTFLAG, PSF FWHM, sky
    noise per pixel, the transient's noiseless flux). Images are centred on the object; see
    :meth:`HostImages.draw_visits`.

    Parameters
    ----------
    dataset : str or Path
        Dataset folder with ``HOSTIMG`` (``elynx add-host-images``).
    survey : str
        Survey label (PHOT ``SURVEY`` and its card), e.g. ``LSST``.
    out : str or Path
        Output folder (made if needed).
    snids : sequence, optional
        Objects to write.
    classes : sequence of str, optional
        Only these classes.
    max_objects : int, optional
        At most this many objects (the first ones by ID, after the other choices).
    visits : int, optional
        At most this many visits per object (brightest plus random ones); default: all.
    pixels : int, default 64
    source : {"hst", "sersic"}, default "hst"
    gradients : bool, default False
    seed : int, default 0
        For the noise and the choice of visits.
    device : str, optional
        PyTorch device (default: CPU).
    overwrite : bool, default False
        Replace files that exist.
    progress : callable, optional
        Called with a progress message.

    Returns
    -------
    dict
        ``objects``, ``visits`` and ``files`` written, and ``out``.
    """
    import torch
    from astropy.io import fits

    say = progress or (lambda m: None)
    ddir = Path(dataset)
    hi = HostImages(ddir)
    card = SurveyCard.load(survey)
    v = read_visits(ddir, card.survey, snids=snids, classes=classes,
                    max_per_object=visits, seed=seed)  # fmt: skip
    ids = list(dict.fromkeys(v.SNID))
    if max_objects is not None:
        ids = sorted(ids)[: int(max_objects)]
    if not ids:
        raise ValueError(f"no {card.survey} observations of the chosen objects")
    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=device or "cpu").manual_seed(int(seed))
    groups = v.groupby("SNID").indices
    n_vis, files = 0, []
    for i, sn in enumerate(ids):
        f = outdir / f"{sn}_{card.survey}.fits"
        if f.exists() and not overwrite:
            raise FileExistsError(f"{f} exists; pass overwrite=True (--overwrite)")
        vv = v.iloc[groups[sn]]
        o = hi.draw_visits(vv, card, pixels=pixels, source=source, gradients=gradients,
                           device=device, generator=gen)  # fmt: skip
        hdr = fits.Header()
        hdr["SNID"] = str(sn)
        hdr["CLASS"] = str(vv.CLASS.iloc[0]) if "CLASS" in vv else ""
        hdr["SURVEY"] = card.survey
        hdr["BUNIT"] = "nJy / pixel"
        hdr["SOURCE"] = (source, "host picture: hst or sersic")
        hdr["GRADIENT"] = (bool(gradients), "colour gradients")
        hdr["HASHOST"] = bool(o["has_host"].any().item())
        hdr["OBJPIXX"] = (float(o["object_pixel"][0]), "object column (0-based); east = +col")
        hdr["OBJPIXY"] = (float(o["object_pixel"][1]), "object row (0-based); north = +row")
        hdr["SEED"] = int(seed)
        hdus: list = [fits.PrimaryHDU(header=hdr)]
        for name in ("science", "reference", "difference"):
            for suffix, key in (("", name), ("_TRUE", f"{name}_noiseless")):
                hdus.append(
                    fits.ImageHDU(
                        o[key].cpu().numpy().astype(np.float32), name=name.upper() + suffix
                    )  # fmt: skip
                )
        bands = vv.BAND.astype(str).str.strip().to_numpy()
        pix = np.array([card.band_value(b, "pixel_scale_arcsec") for b in bands], float)
        tab = fits.BinTableHDU.from_columns(
            [
                fits.Column("MJD", "D", array=vv.MJD.to_numpy(float)),
                fits.Column("BAND", "8A", array=bands.astype("U8")),
                fits.Column("PHOTFLAG", "J", array=vv.PHOTFLAG.to_numpy(np.int32)),
                fits.Column("PSF_FWHM", "E", unit="arcsec", array=o["psf_fwhm"].cpu().numpy()),
                fits.Column("PIXEL_SCALE", "E", unit="arcsec", array=pix),
                fits.Column("SKY_SIGMA", "E", unit="nJy", array=o["sky_sigma"].cpu().numpy()),
                fits.Column("SIM_FLUXCAL_TRUE", "E", array=vv.SIM_FLUXCAL_TRUE.to_numpy(float)),
            ],
            name="VISITS",
        )
        hdus.append(tab)
        fits.HDUList(hdus).writeto(f, overwrite=True)
        files.append(f.name)
        n_vis += len(vv)
        if (i + 1) % 100 == 0:
            say(f"  {i + 1}/{len(ids)} objects")
    return {"objects": len(files), "visits": n_vis, "files": files, "out": str(outdir)}


def _as_images(images) -> dict:
    if isinstance(images, (HostImages, str, Path)):
        images = {None: images}
    return {k: v if isinstance(v, HostImages) else HostImages(v) for k, v in images.items()}


class HostImageLoader:
    """A loader that adds host-galaxy reference images to every batch.

    The images are drawn after the batch is made, on the batch's device (the GPU, if the
    loader puts batches there), for each chosen survey. The loader's order, epochs and
    :meth:`state_dict` are unchanged.

    Adds to each batch:

    ``host_image``            dict survey -> (B, n_bands, pixels, pixels) images [nJy / pixel]
    ``host_image_noiseless``  the same without sky noise (a target)
    ``has_host``              (B,) bool; objects without a host get empty images

    and, with ``real``, for each real source (``elynx add-real-host-images``):

    ``host_image_real``       dict source -> (B, n_bands, pixels, pixels) real stamps [nJy / pixel]
    ``host_bad_real``         dict source -> bad pixels (bool, same shape)
    ``host_noise_real``       dict source -> (B, n_bands) noise per pixel [nJy]

    and, with ``visits`` > 0, images of up to that many observations of each object by
    ``visit_survey`` (:meth:`HostImages.draw_visits`; always centred on the object):

    ``visit_image``           dict ``science``, ``reference``, ``difference`` and their
                              ``*_noiseless`` versions -> (B, visits, pixels, pixels) [nJy / pixel]
    ``visit_mask``            (B, visits) bool, False for empty slots
    ``visit_mjd``             (B, visits) observation times (0 in empty slots)
    ``visit_band``            (B, visits) band index in the survey card (-1 in empty slots)

    Parameters
    ----------
    loader : Loader
        From :func:`~elynx_data.torch_data.make_loader` (or a recipe).
    images : HostImages, path, or dict
        The dataset's host images; for exports of several datasets, a dict dataset name ->
        HostImages or path.
    surveys : list of str, SurveyCard or path, optional
        Surveys to draw: labels (the export's cards first, then the built-in cards), or cards
        or card files. Default: all the loader's surveys with a card. A survey doesn't need to
        be in the export: images of any survey can be drawn.
    bands : dict of str to list of str, optional
        Bands per survey (default: all bands of the card).
    real : list of str, optional
        Real survey images to add, e.g. ``["legacysurveys", "sdss"]``. Pass ``surveys=[]`` for
        real images only.
    real_bands : dict of str to list of str, optional
        Bands per real source (default: all).
    pixels : int, default 64
    source : {"hst", "sersic"}, default "hst"
    centre : {"object", "host"}, default "object"
    extra_depth : float, default 1.25
        Reference-image depth beyond one visit [mag].
    noise : bool, default True
    augment : bool, default True
        Random 90-degree turns and mirror flips, the same for all surveys of an object.
    band_flux : {"auto", "spectrum", "catalogue"}, default "auto"
        Host brightness per band, as in :meth:`HostImages.draw`.
    gradients : bool, default False
        Colour gradients, as in :meth:`HostImages.draw`.
    visits : int, default 0
        Per-visit images of up to this many observations per object (0: none). The visits are
        picked once, when the loader is made: the one where the transient is brightest, plus
        others at random (``seed``).
    visit_survey : str, optional
        Survey of the visits (PHOT ``SURVEY``); default: the first of ``surveys``.
    seed : int, default 0
        For the noise and the augmentations (also changes with the epoch and batch).
    """

    def __init__(
        self,
        loader: Any,
        images: HostImages | str | Path | dict,
        surveys: list[str | SurveyCard | Path] | None = None,
        bands: dict[str, list[str]] | None = None,
        pixels: int = 64,
        source: str = "hst",
        real: list[str] | None = None,
        real_bands: dict[str, list[str]] | None = None,
        centre: str = "object",
        extra_depth: float = 1.25,
        noise: bool = True,
        augment: bool = True,
        seed: int = 0,
        band_flux: str = "auto",
        gradients: bool = False,
        visits: int = 0,
        visit_survey: str | None = None,
    ):
        self.base = loader
        self.images = _as_images(images)
        from elynx_data.surveycard import load_cards

        known = loader.dataset.batch_info["cards"]
        self.cards: dict[str, SurveyCard] = {}
        default = [c for c in loader.dataset.surveys if c.upper() in known]
        for x in surveys if surveys is not None else default:
            card: SurveyCard | None
            if isinstance(x, SurveyCard):
                card = x
            elif isinstance(x, Path) or (isinstance(x, str) and x.endswith((".yaml", ".yml"))):
                card = SurveyCard.load(x)
            else:
                card = known.get(str(x).upper()) or load_cards([str(x)]).get(str(x).upper())
                if card is None:
                    raise ValueError(f"no survey card for {x}")
            self.cards[card.survey] = card
        bands = {str(k).upper(): v for k, v in (bands or {}).items()}
        self.bands = {x: list(bands.get(x) or c.bands) for x, c in self.cards.items()}
        self.kw = {
            "pixels": pixels,
            "source": source,
            "centre": centre,
            "extra_depth": extra_depth,
            "noise": noise,
            "band_flux": band_flux,
            "gradients": gradients,
        }
        self.augment, self.seed = bool(augment), int(seed)
        self.visits = int(visits)
        self.visit_card: SurveyCard | None = None
        self._visits: dict = {}
        if self.visits > 0:
            label = visit_survey or next(iter(self.cards), None)
            if label is None:
                raise ValueError("visits need a survey: pass visit_survey")
            label = str(label).upper()
            self.visit_card = self.cards.get(label) or load_cards([label]).get(label)
            if self.visit_card is None:
                raise ValueError(f"no survey card for {label}")
            for h in {id(h): h for h in self.images.values()}.values():
                v = read_visits(h.path.parent, label, max_per_object=self.visits, seed=self.seed)
                pos = v.groupby("SNID").indices
                self._visits[id(h)] = (v, pos)
        self.real = list(real or [])
        self.real_bands = dict(real_bands or {})
        for h in self.images.values():
            miss = [x for x in self.real if x not in h.real_sources]
            if miss:
                raise ValueError(f"no real images {miss} in {h.path}")

    # the loader interface, unchanged
    def __len__(self) -> int:
        return len(self.base)

    @property
    def dataset(self) -> Any:
        """The loader's dataset."""
        return self.base.dataset

    @property
    def epoch(self) -> int:
        """The current epoch."""
        return self.base.epoch

    def set_epoch(self, epoch: int) -> None:
        """Start the given epoch from its first batch (see ``Loader.set_epoch``).

        Parameters
        ----------
        epoch : int
        """
        self.base.set_epoch(epoch)

    def state_dict(self) -> dict:
        """Where training is (see ``Loader.state_dict``); images add no state."""
        return self.base.state_dict()

    def load_state_dict(self, state: dict) -> None:
        """Resume (see ``Loader.load_state_dict``).

        Parameters
        ----------
        state : dict
            From :meth:`state_dict`.
        """
        self.base.load_state_dict(state)

    def rows(self, index: torch.Tensor | np.ndarray) -> tuple[list, np.ndarray]:
        """The host images and their rows for each object of a batch.

        Parameters
        ----------
        index : torch.Tensor or numpy.ndarray
            The batch's ``index``.

        Returns
        -------
        list of HostImages
            One per object (the one of its dataset).
        numpy.ndarray
            Rows of each object in its HostImages (-1 when unknown).
        """
        import torch

        idx = index.cpu().numpy() if isinstance(index, torch.Tensor) else np.asarray(index)
        keys = self.base.dataset.keys(idx)
        out_imgs, rows = [], np.full(len(keys), -1, np.int64)
        for ds, _snid in keys:
            h = self.images.get(ds, self.images.get(None))
            if h is None:
                raise KeyError(f"no host images for dataset {ds}")
            out_imgs.append(h)
        for h in {id(h): h for h in out_imgs}.values():
            sel = np.array([x is h for x in out_imgs])
            rows[sel] = h.rows([k[1] for k, m in zip(keys, sel, strict=True) if m])
        return out_imgs, rows

    def add(self, batch: dict, epoch: int = 0, number: int = 0) -> dict:
        """Add host images to one batch (what iterating does).

        Parameters
        ----------
        batch : dict
        epoch, number : int
            Epoch and batch number, for the random numbers.

        Returns
        -------
        dict
            The same batch, with ``host_image``, ``host_image_noiseless`` and ``has_host``.
        """
        import torch

        dev = batch["index"].device
        his, rows = self.rows(batch["index"])
        gen = torch.Generator(device=dev).manual_seed(
            (self.seed * 1_000_003 + epoch * 100_003 + number) % (2**63)
        )
        n = len(rows)
        want = {sv: (card, self.bands[sv]) for sv, card in self.cards.items()}
        imgs: dict = {}
        clean: dict = {}
        has = torch.zeros(n, dtype=torch.bool, device=dev)
        real: dict = {"image": {}, "bad": {}, "noise_sigma": {}}
        groups = {id(h): h for h in his}
        for h in groups.values():
            sel = np.flatnonzero([x is h for x in his])
            ix = torch.as_tensor(sel, device=dev)
            r = rows[sel]
            hi = np.where(r >= 0, h._o["HOST_INDEX"][np.clip(r, 0, None)], -1)
            has[ix] = torch.as_tensor(hi >= 0, device=dev)
            for src in self.real:
                o = h.draw_real(
                    r,
                    src,
                    bands=self.real_bands.get(src),
                    pixels=self.kw["pixels"],
                    centre=self.kw["centre"],
                    device=dev,
                )
                for key in real:
                    if src not in real[key]:
                        real[key][src] = torch.zeros(
                            (n, *o[key].shape[1:]), dtype=o[key].dtype, device=dev
                        )
                    real[key][src][ix] = o[key]
            if not want:
                continue
            out = h.draw_surveys(r, want, device=dev, generator=gen, **self.kw)
            for sv, o in out.items():
                if len(groups) == 1:
                    imgs[sv], clean[sv] = o["image"], o["noiseless"]
                    continue
                for d, key in ((imgs, "image"), (clean, "noiseless")):
                    if sv not in d:
                        d[sv] = torch.zeros((n, *o[key].shape[1:]), device=dev)
                    d[sv][ix] = o[key]
        vis: dict = {}
        if self.visits > 0:
            vis = self._add_visits(his, rows, gen, dev)
        if self.augment:
            turns = torch.randint(0, 4, (n,), generator=gen, device=dev)
            flips = torch.randint(0, 2, (n,), generator=gen, device=dev).bool()
            for d in (imgs, clean, real["image"], real["bad"], vis.get("visit_image", {})):
                for sv, x in d.items():
                    x = torch.where(flips[:, None, None, None], x.flip(-1), x)
                    y = x.clone()
                    for q in (1, 2, 3):
                        m = turns == q
                        if m.any():
                            y[m] = torch.rot90(x[m], q, (-2, -1))
                    d[sv] = y
        batch["host_image"], batch["host_image_noiseless"], batch["has_host"] = imgs, clean, has
        if self.real:
            batch["host_image_real"] = real["image"]
            batch["host_bad_real"] = real["bad"]
            batch["host_noise_real"] = real["noise_sigma"]
        batch.update(vis)
        return batch

    def _add_visits(self, his: list, rows: np.ndarray, gen: Any, dev: Any) -> dict:
        """Per-visit images of a batch's objects (see the class notes)."""
        import torch

        assert self.visit_card is not None
        n, k, p = len(rows), self.visits, int(self.kw["pixels"])  # type: ignore[call-overload]
        base = ("science", "reference", "difference")
        keys = base + tuple(f"{x}_noiseless" for x in base)
        img = {x: torch.zeros((n, k, p, p), device=dev) for x in keys}
        mask = torch.zeros((n, k), dtype=torch.bool, device=dev)
        mjd = torch.zeros((n, k), dtype=torch.float64, device=dev)
        band = torch.full((n, k), -1, dtype=torch.long, device=dev)
        bidx = {b: i for i, b in enumerate(self.visit_card.bands)}
        for h in {id(h): h for h in his}.values():
            v, pos = self._visits[id(h)]
            sel = np.flatnonzero([x is h for x in his])
            snids = h.objects.SNID.astype(str).to_numpy()
            take: list[int] = []
            obj: list[int] = []
            slot: list[int] = []
            for i in sel:
                if rows[i] < 0:
                    continue
                at = pos.get(snids[rows[i]])
                if at is None:
                    continue
                take.extend(at)
                obj.extend([int(i)] * len(at))
                slot.extend(range(len(at)))
            if not take:
                continue
            vv = v.iloc[np.asarray(take)]
            out = h.draw_visits(
                vv,
                self.visit_card,
                pixels=p,
                source=self.kw["source"],
                extra_depth=self.kw["extra_depth"],
                noise=self.kw["noise"],
                gradients=self.kw["gradients"],
                band_flux=self.kw["band_flux"],
                device=dev,
                generator=gen,
            )
            oi = torch.as_tensor(np.asarray(obj), device=dev)
            si = torch.as_tensor(np.asarray(slot), device=dev)
            for x in keys:
                img[x][oi, si] = out[x]
            mask[oi, si] = True
            mjd[oi, si] = torch.as_tensor(vv.MJD.to_numpy(float).copy(), device=dev)
            band[oi, si] = torch.as_tensor(
                [bidx.get(str(b).strip(), -1) for b in vv.BAND], device=dev
            )
        return {"visit_image": img, "visit_mask": mask, "visit_mjd": mjd, "visit_band": band}

    def __iter__(self) -> Iterator[dict]:
        ep = self.base.epoch
        start = self.base.sampler.skip
        for i, b in enumerate(self.base):
            yield self.add(b, ep, start + i)
