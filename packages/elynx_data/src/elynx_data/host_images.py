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

Limits (also in ``docs/host_images.md``): one picture per galaxy, so no colour gradients (every
band has the F814W shape); the PSF is a Gaussian; the galaxy's own photon noise is left out;
HST stamps keep the HST noise (about mag 27 deep), also in the "noiseless" image.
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

        Returns
        -------
        dict
            ``image`` and ``noiseless``: (B, n_bands, pixels, pixels) float32 tensors [nJy per
            pixel]; ``has_host`` (B,) bool; ``noise_sigma`` (n_bands,) [nJy per pixel];
            ``object_pixel`` (B, 2) column and row of the object in the image; ``bands``.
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
    ) -> dict:
        """:meth:`draw` for several surveys at once (each stamp is transformed only once).

        Parameters
        ----------
        rows : array-like
        surveys : dict
            Label -> (SurveyCard, list of bands).
        pixels, source, centre, extra_depth, noise, device, generator, band_flux
            As in :meth:`draw`.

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

        def spectrum(sel: np.ndarray, b: int, sig_max: float):
            # stamps of `sel`, summed in b x b blocks, padded by 5 blur sigmas (in steps of 8
            # pixels) so no light wraps around; reused by bands that need the same
            pad = int(8 * math.ceil(max(5.0 * sig_max, 1.0) / 8))
            key = (b, pad, sel.tobytes())
            if key not in spectra:
                x = st[torch.as_tensor(sel, device=dev)].to(torch.float32)
                if b > 1:
                    x = torch.nn.functional.avg_pool2d(x[:, None], b)[:, 0] * (b * b)
                spectra[key] = stamp_spectrum(x, pad)
            return spectra[key]

        off = np.c_[ob["OFFSET_EAST"][r], ob["OFFSET_NORTH"][r]]
        off = np.where(has[:, None], off, 0.0)
        cen = t(-off if centre == "object" else np.zeros_like(off))
        ssum = t(hb[f"STAMP_SUM_{source.upper()}"][hh])
        ang = t(np.where(has, ob["ANGLE_DEG"][r], 0.0))
        dmag = np.where(has, ob["DMAG"][r], 0.0)
        nobj = len(rows)
        result = {}
        for label, (card, bands) in surveys.items():
            piv = np.array([card.curve_summary(b)["pivot_A"] for b in bands])
            mags = band_magnitudes(self._sed[hh], dmag, piv)
            if use_spec:
                for bi, b in enumerate(bands):
                    sm = self._spectrum_mags(card, b)[r]
                    mags[:, bi] = np.where(np.isfinite(sm), sm, mags[:, bi])
            flux = np.where(has[:, None] & np.isfinite(mags), 10 ** (-0.4 * (mags - NJY_ZP)), 0.0)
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
                # blur still to add, in stamp pixels; where it is wide, sum the stamp in
                # blocks first (2, 4 or 8 pixels) - much faster, and the block's own width is
                # taken out of the blur
                var = np.clip(psf**2 - ref_np**2, 0, None) * FWHM_TO_SIGMA**2 + pix**2 / 12
                sig = np.sqrt(var) / scale_np
                # blocks stay under an eighth of the blur sigma and a quarter of a survey pixel,
                # so resampling keeps the total light (to about 0.05%)
                lim = np.minimum(sig / 8.0, pix / (4.0 * scale_np))
                blk = np.clip(2 ** np.floor(np.log2(np.maximum(lim, 1.0))), 1, 8)
                im = torch.empty((nobj, pixels, pixels), device=dev)
                for b in np.unique(blk).astype(int):
                    sel = np.flatnonzero(blk == b)
                    # FWHM of a b-pixel box, as a Gaussian of the same variance
                    box = b * scale_np[sel] / math.sqrt(12.0) / FWHM_TO_SIGMA
                    ix = torch.as_tensor(sel, device=dev)
                    im[ix] = render_spectrum(
                        spectrum(sel, b, float(sig[sel].max()) / b),
                        n // b,
                        t(scale_np[sel] * b),
                        t(np.sqrt(ref_np[sel] ** 2 + box**2)),
                        ang[ix],
                        cen[ix],
                        pixels,
                        t(np.full(len(sel), pix)),
                        t(np.full(len(sel), psf)),
                        ssum[ix],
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
            }
        return result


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
        }
        self.augment, self.seed = bool(augment), int(seed)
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
        if self.augment:
            turns = torch.randint(0, 4, (n,), generator=gen, device=dev)
            flips = torch.randint(0, 2, (n,), generator=gen, device=dev).bool()
            for d in (imgs, clean, real["image"], real["bad"]):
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
        return batch

    def __iter__(self) -> Iterator[dict]:
        ep = self.base.epoch
        start = self.base.sampler.skip
        for i, b in enumerate(self.base):
            yield self.add(b, ep, start + i)
