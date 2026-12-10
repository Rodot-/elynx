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
3. scale it to the host's brightness in that band (the host's u..Ks magnitudes, read off at the
   band's pivot wavelength);
4. add Gaussian sky noise for a reference image ``extra_depth`` magnitudes deeper than one
   visit (card depth, default +1.25 mag).

Everything runs in PyTorch, on the GPU if you give a CUDA device. The noiseless image is
returned too, as a target.

Limits (also in ``docs/host_images.md``): one picture per galaxy, so no colour gradients (every
band has the F814W shape); the PSF is a Gaussian; the galaxy's own photon noise is left out;
HST stamps keep the HST noise (about mag 27 deep), also in the "noiseless" image.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from elynx_data.surveycard import SurveyCard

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
    stamps,
    stamp_scale,
    ref_psf,
    angle_deg,
    centre,
    out_pixels: int,
    out_scale,
    out_psf,
    stamp_sum,
):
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
    import torch
    import torch.nn.functional as tfn

    n = stamps.shape[1]
    dev, dt = stamps.device, torch.float32
    s = stamps.to(dt)
    # 1. blur in Fourier space: survey PSF minus the stamp's PSF, plus the pixel's own width
    var = (out_psf**2 - ref_psf**2).clamp(min=0) * FWHM_TO_SIGMA**2 + out_scale**2 / 12.0
    sig_pix = var.sqrt() / stamp_scale  # in stamp pixels
    # pad by n on each side so blurred light has room before the image wraps around
    s = tfn.pad(s, (n, n, n, n))
    p_ = 3 * n
    f = torch.fft.rfft2(s)
    fy = torch.fft.fftfreq(p_, device=dev)[:, None]
    fx = torch.fft.rfftfreq(p_, device=dev)[None, :]
    k2 = (fx**2 + fy**2)[None]
    f = f * torch.exp(-2.0 * math.pi**2 * sig_pix[:, None, None] ** 2 * k2)
    s = torch.fft.irfft2(f, s=(p_, p_))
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
            np.arange(len(self.objects)),
            index=pd.MultiIndex.from_arrays([self.objects.CLASS, self.objects.SNID.astype(str)]),
        )

    def rows(self, classes, snids) -> np.ndarray:
        """Rows of :attr:`objects` for some objects (-1 when unknown).

        Parameters
        ----------
        classes, snids : array-like
            Class names (``MODEL``, as in the dataset folder names) and SNIDs.

        Returns
        -------
        numpy.ndarray
        """
        idx = pd.MultiIndex.from_arrays([np.asarray(classes), np.asarray(snids).astype(str)])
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
        h = self.objects.HOST_INDEX.to_numpy()[rows]
        if by == "host":
            return np.where(h >= 0, h, -1)
        g = self.hosts.GALSIM_INDEX.to_numpy()
        return np.where(h >= 0, g[np.clip(h, 0, None)], -1)

    def draw(
        self,
        rows,
        card: SurveyCard | str,
        bands: list[str] | None = None,
        pixels: int = 64,
        source: str = "hst",
        centre: str = "object",
        extra_depth: float = 1.25,
        noise: bool = True,
        device=None,
        generator=None,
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

        Returns
        -------
        dict
            ``image`` and ``noiseless``: (B, n_bands, pixels, pixels) float32 tensors [nJy per
            pixel]; ``has_host`` (B,) bool; ``noise_sigma`` (n_bands,) [nJy per pixel];
            ``object_pixel`` (B, 2) column and row of the object in the image; ``bands``.
        """
        import torch

        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        if centre not in ("object", "host"):
            raise ValueError("centre must be 'object' or 'host'")
        card = SurveyCard.load(card) if isinstance(card, str) else card
        bands = list(bands or card.bands)
        rows = np.asarray(rows, np.int64)
        has = rows >= 0
        o = self.objects.iloc[np.clip(rows, 0, None)]
        h_idx = np.where(has, o.HOST_INDEX.to_numpy(), -1)
        has &= h_idx >= 0
        h = self.hosts.iloc[np.clip(h_idx, 0, None)]
        st = np.asarray(self.stamps[source][np.clip(h_idx, 0, None)], np.float32)
        k = np.where(has, o.SCALE.to_numpy(), 1.0)
        dev = torch.device(device) if device is not None else torch.device("cpu")

        def t(a):
            return torch.as_tensor(np.asarray(a, np.float32), device=dev)

        off = np.c_[o.OFFSET_EAST.to_numpy(), o.OFFSET_NORTH.to_numpy()]
        off = np.where(has[:, None], off, 0.0)
        cen = -off if centre == "object" else np.zeros_like(off)
        ssum = h[f"STAMP_SUM_{source.upper()}"].to_numpy()
        piv = np.array([card.curve_summary(b)["pivot_A"] for b in bands])
        mags = band_magnitudes(
            h[list(SED_BANDS)].to_numpy(float), np.where(has, o.DMAG.to_numpy(), 0.0), piv
        )
        flux = np.where(has[:, None] & np.isfinite(mags), 10 ** (-0.4 * (mags - NJY_ZP)), 0.0)
        nobj = len(rows)
        imgs, sigmas = [], []
        for bi, b in enumerate(bands):
            psf = card.band_value(b, "psf_fwhm_arcsec")
            pix = card.band_value(b, "pixel_scale_arcsec")
            depth = card.band_value(b, "depth_5sigma_mag")
            if psf is None or pix is None or depth is None:
                raise ValueError(f"{card.survey} {b}: the card needs psf, pixel scale and depth")
            im = render(
                t(st),
                t(h.PIXEL_SCALE_ARCSEC.to_numpy() * k),
                t(h.REF_PSF_FWHM_ARCSEC.to_numpy() * k),
                t(np.where(has, o.ANGLE_DEG.to_numpy(), 0.0)),
                t(cen),
                pixels,
                t(np.full(nobj, pix)),
                t(np.full(nobj, psf)),
                t(ssum),
            )
            imgs.append(im * t(flux[:, bi])[:, None, None])
            sigmas.append(noise_sigma_per_pixel(depth + extra_depth, psf, pix))
        clean = torch.stack(imgs, dim=1)
        sig = torch.tensor(sigmas, dtype=torch.float32, device=dev)
        noisy = clean
        if noise:
            eps = torch.randn(clean.shape, generator=generator, device=dev)
            noisy = clean + eps * sig[None, :, None, None]
        pix0 = np.array([card.band_value(b, "pixel_scale_arcsec") for b in bands])[0]
        c0 = (pixels - 1) / 2.0
        obj_pix = np.c_[
            c0 + (0 if centre == "object" else off[:, 0] / pix0),
            c0 + (0 if centre == "object" else off[:, 1] / pix0),
        ]
        return {
            "image": noisy,
            "noiseless": clean,
            "has_host": torch.as_tensor(has, device=dev),
            "noise_sigma": sig,
            "object_pixel": torch.as_tensor(obj_pix, dtype=torch.float32, device=dev),
            "bands": bands,
        }
