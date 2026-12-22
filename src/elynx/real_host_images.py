"""Real survey images of each host galaxy (``elynx add-real-host-images``).

Every host in an elynx dataset is a real COSMOS galaxy, so real surveys have pictures of the very
same galaxies. This module cuts a small stamp around each host from a survey's own deep images
(downloaded once as a few large tiles, see :data:`SOURCES`) and stores it next to the
``HOSTIMG`` pictures made by :mod:`elynx.host_images`. A real stamp keeps the survey's true blur,
noise, depth and neighbouring objects.

Stamps are oriented like the other host pictures: column = east, row = north, with the host in
the centre pixel (its sub-pixel position is stored). Sources whose pixels are already aligned with
north and east (Legacy Surveys, Pan-STARRS1) are cut without resampling; tilted ones (SDSS, the
JWST COSMOS-Web mosaics) are resampled with a cubic spline. Values are in nJy per pixel.

Nothing about the object is changed: the stamp shows the host as it is in the sky. The object's
small differences in redshift and brightness from its catalogue host (``SCALE``, ``DMAG`` in
``HOSTIMG/objects.parquet``) are applied later, by brightness only (see ``elynx_data``).
"""

from __future__ import annotations

import bz2
import io
import json
import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage

from elynx import recipe

NJY_PER_NANOMAGGY = 3631.0  # 1 nanomaggy = 3.631 microJy
VERSION = 1


@dataclass(frozen=True)
class Source:
    """A real-image survey that can be cut into host stamps.

    Attributes
    ----------
    name : str
        Short name used in file names (``real_<name>.npy``).
    title : str
        Plain-language name.
    bands : tuple of str
        Band names, in the order stored.
    pivot_nm : tuple of float
        Pivot wavelength of each band, in nm.
    pixel_scale : float
        Output pixel size in arcsec (the survey's own pixel size).
    pixels : int
        Stamp width and height in pixels.
    folder : str
        Sub-folder of the image folder that holds the downloaded tiles.
    credit : str
        Who to cite.
    typical_psf_fwhm : dict
        Typical PSF FWHM (arcsec) per band, used when a tile doesn't give one.
    """

    name: str
    title: str
    bands: tuple[str, ...]
    pivot_nm: tuple[float, ...]
    pixel_scale: float
    pixels: int
    folder: str
    credit: str
    typical_psf_fwhm: dict = field(default_factory=dict)


SOURCES: dict[str, Source] = {
    "legacysurveys": Source(
        name="legacysurveys",
        title="DESI Legacy Imaging Surveys DR10 (DECam, south)",
        bands=("g", "r", "i", "z"),
        pivot_nm=(482.0, 642.0, 782.0, 917.0),
        pixel_scale=0.262,
        pixels=64,
        folder="legacysurveys_dr10/coadd",
        credit="Dey et al. 2019, AJ 157, 168 (Legacy Surveys); DR10",
        typical_psf_fwhm={"g": 1.3, "r": 1.2, "i": 1.1, "z": 1.1},
    ),
    "panstarrs1": Source(
        name="panstarrs1",
        title="Pan-STARRS1 3pi stacks (DR2)",
        bands=("g", "r", "i", "z", "y"),
        pivot_nm=(485.0, 621.0, 754.0, 867.0, 963.0),
        pixel_scale=0.25,
        pixels=64,
        folder="panstarrs1_stacks",
        credit="Chambers et al. 2016, arXiv:1612.05560; Waters et al. 2020, ApJS 251, 4",
        typical_psf_fwhm={"g": 1.31, "r": 1.19, "i": 1.11, "z": 1.07, "y": 1.02},
    ),
    "sdss": Source(
        name="sdss",
        title="SDSS DR17 calibrated frames (single visits)",
        bands=("u", "g", "r", "i", "z"),
        pivot_nm=(356.0, 472.0, 619.0, 750.0, 896.0),
        pixel_scale=0.396,
        pixels=64,
        folder="sdss_dr17/frames",
        credit="York et al. 2000, AJ 120, 1579; Abdurro'uf et al. 2022, ApJS 259, 35 (DR17)",
        typical_psf_fwhm={"u": 1.5, "g": 1.4, "r": 1.3, "i": 1.2, "z": 1.2},
    ),
    "ztf": Source(
        name="ztf",
        title="ZTF reference images (DR, IRSA)",
        bands=("g", "r", "i"),
        pivot_nm=(472.0, 642.0, 788.0),
        pixel_scale=1.0,
        pixels=64,
        folder="ztf_ref/refs",
        credit="Bellm et al. 2019, PASP 131, 018002; Masci et al. 2019, PASP 131, 018003",
        typical_psf_fwhm={"g": 2.1, "r": 2.0, "i": 2.0},
    ),
    # COSMOS-Web DR1 NIRCam mosaics (issue #25): 20 tiles of 0.06" pixels covering 0.54 deg²,
    # about a quarter of the COSMOS hosts. The mosaics are rotated by 20°, so stamps are
    # resampled. Bigger stamps than the ground-based surveys, since the pixels are 4-17x smaller.
    "jwst": Source(
        name="jwst",
        title="JWST NIRCam, COSMOS-Web DR1 mosaics (60 mas)",
        bands=("F115W", "F150W", "F277W", "F444W"),
        pivot_nm=(1154.0, 1501.0, 2762.0, 4404.0),  # as elynx's JWST survey card
        pixel_scale=0.06,
        pixels=256,
        folder="cosmosweb_dr1",
        credit=(
            "Casey et al. 2023, ApJ 954, 31 (COSMOS-Web); Franco et al. 2026, ApJ 999, 200 "
            "(NIRCam mosaics); Shuntov et al. 2025, A&A 704, A339 (COSMOS2025); data from the "
            "COSMOS2025 portal, hosted on the CANDIDE cluster at the IAP"
        ),
        # in-flight FWHM of the instrument (JWST user documentation, from P330E); the 60 mas
        # mosaics are somewhat broader, mostly in the short-wavelength bands
        typical_psf_fwhm={"F115W": 0.040, "F150W": 0.050, "F277W": 0.092, "F444W": 0.145},
    ),
}


# --------------------------------------------------------------------------------- tiles
@dataclass
class Tile:
    """One downloaded image in one band, ready to cut.

    Attributes
    ----------
    name : str
    image : numpy.ndarray
        nJy per pixel.
    sigma : numpy.ndarray or None
        Noise (nJy per pixel) of each pixel, when the survey gives it.
    bad : numpy.ndarray
        True where a pixel has no data or is flagged.
    wcs : astropy.wcs.WCS
    psf_fwhm : float
        Arcsec (NaN when unknown).
    """

    name: str
    image: np.ndarray
    sigma: np.ndarray | None
    bad: np.ndarray
    wcs: WCS
    psf_fwhm: float
    _spline: np.ndarray | None = None

    def spline(self) -> np.ndarray:
        """Cubic-spline coefficients of the image, computed once per tile for resampling.

        Returns
        -------
        numpy.ndarray
        """
        if self._spline is None:
            self._spline = ndimage.spline_filter(self.image, order=3, mode="constant")
        return self._spline


def list_tiles(source: Source, images: Path) -> dict[str, list[Path]]:
    """Downloaded tiles of a source, per band.

    Parameters
    ----------
    source : Source
    images : Path
        Folder holding the source's sub-folder (``source.folder``).

    Returns
    -------
    dict
        Band name to a sorted list of image files.
    """
    d = Path(images) / source.folder
    pats = {
        "legacysurveys": "legacysurvey-*-image-{b}.fits.fz",
        "panstarrs1": "rings.v3.skycell.*.stk.{b}.unconv.fits",
        "sdss": "frame-{b}-*.fits.bz2",
        "ztf": "ztf_*_z{b}_c*_q*_refimg.fits",
        "jwst": "mosaic_nircam_{bl}_COSMOS-Web_60mas_*_sci.fits.gz",
    }[source.name]
    return {b: sorted(d.glob(pats.format(b=b, bl=b.lower()))) for b in source.bands}


def _ps1_unscale(a: np.ndarray, h: fits.Header) -> np.ndarray:
    """Undo Pan-STARRS1's asinh pixel scaling (values back to linear counts)."""
    soft, off = h.get("BSOFTEN"), h.get("BOFFSET")
    if soft is None or off is None:
        return a
    return off + soft * 2.0 * np.sinh(a / (2.5 / np.log(10.0)))


def read_tile(source: Source, path: Path) -> Tile:
    """Read one tile in nJy, with its noise, bad pixels, WCS and PSF size.

    Parameters
    ----------
    source : Source
    path : Path
        The tile's image file (see :func:`list_tiles`).

    Returns
    -------
    Tile
    """
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return _read_tile(source, path)


def _read_tile(source: Source, path: Path) -> Tile:
    if source.name == "legacysurveys":
        with fits.open(path) as hl:
            img = hl[1].data.astype(np.float32) * NJY_PER_NANOMAGGY
            wcs = WCS(hl[1].header)
        with fits.open(str(path).replace("-image-", "-invvar-")) as hl:
            iv = hl[1].data.astype(np.float32)
        sig = np.where(iv > 0, NJY_PER_NANOMAGGY / np.sqrt(np.maximum(iv, 1e-30)), np.inf)
        bad = ~(iv > 0) | ~np.isfinite(img)
        psf = np.nan
        pf = Path(str(path).replace("-image-", "-psfsize-"))
        if pf.exists():
            with fits.open(pf) as hl:
                ps = hl[1].data
            ok = ps > 0
            psf = float(np.median(ps[ok])) if ok.any() else np.nan
        return Tile(path.name, img, sig.astype(np.float32), bad, wcs, psf)
    if source.name == "panstarrs1":
        with fits.open(path) as hl:
            h = hl[1].header
            img = _ps1_unscale(hl[1].data.astype(np.float64), h)
            wcs = WCS(h)
        with fits.open(str(path).replace(".unconv.fits", ".unconv.wt.fits")) as hl:
            var = _ps1_unscale(hl[1].data.astype(np.float64), hl[1].header)
        # zero point = FPA.ZP + 2.5 log10(EXPTIME), as STScI documents for stacks (EXPTIME is
        # the sum of the visits; the per-pixel exposure map does not explain the offsets seen)
        zp = h.get("FPA.ZP", 25.0) + 2.5 * np.log10(h["EXPTIME"])
        k = 3631e9 * 10 ** (-0.4 * zp)  # nJy per count
        mpath = Path(str(path).replace(".unconv.fits", ".unconv.mask.fits"))
        bad = ~np.isfinite(img) | ~(var > 0)
        if mpath.exists():
            with fits.open(mpath) as hl:
                m = hl[1].data
            # 0x0001 detector bad, 0x0004 not covered, 0x0008 sat, 0x0080 cr...: keep it simple,
            # call a pixel bad when it has no data or is saturated / dead
            bad |= (m & (0x0001 | 0x0002 | 0x0004 | 0x0008)) != 0
        img = np.where(np.isfinite(img), img * k, 0.0).astype(np.float32)
        sig = np.where(var > 0, np.sqrt(np.maximum(var, 0)) * k, np.inf).astype(np.float32)
        return Tile(path.name, img, sig, bad, wcs, np.nan)
    if source.name == "sdss":
        with fits.open(io.BytesIO(bz2.open(path).read())) as hl:
            h = hl[0].header
            img = hl[0].data.astype(np.float32) * NJY_PER_NANOMAGGY
            wcs = WCS(h)
        bad = ~np.isfinite(img)
        img = np.where(bad, 0.0, img).astype(np.float32)
        return Tile(path.name, img, None, bad, wcs, np.nan)
    if source.name == "ztf":
        with fits.open(path) as hl:
            h = hl[0].header
            dn = hl[0].data.astype(np.float32)
            wcs = WCS(h)
        k = 3631e9 * 10 ** (-0.4 * float(h["MAGZP"]))  # nJy per DN
        upath = Path(str(path).replace("_refimg.fits", "_refunc.fits"))
        zsig: np.ndarray | None = None
        unc = np.ones_like(dn)
        if upath.exists():
            with fits.open(upath) as hl:
                unc = hl[0].data.astype(np.float32)
            zsig = np.where(unc > 0, unc * k, np.inf).astype(np.float32)
        bad = ~np.isfinite(dn) | ~(unc > 0)
        # reference images keep their sky: subtract a smooth local background
        dn = np.where(bad, np.nan, dn)
        dn = dn - background(dn)
        img = np.where(bad | ~np.isfinite(dn), 0.0, dn * k).astype(np.float32)
        psf = np.nan
        for key in ("SEEING", "MEDFWHM", "FWHM"):
            if key in h and np.isfinite(float(h[key])) and float(h[key]) > 0:
                psf = float(h[key])
                break
        return Tile(path.name, img, zsig, bad, wcs, psf)
    if source.name == "jwst":
        # MJy/sr; one pixel covers PIXAR_SR steradians, and 1 MJy = 1e15 nJy
        with fits.open(path) as hl:
            h = hl[0].header
            sci = hl[0].data.astype(np.float32)
            wcs = WCS(h)
        k = float(h["PIXAR_SR"]) * 1e15
        epath = Path(str(path).replace("_sci.fits", "_err.fits"))
        err: np.ndarray | None = None
        if epath.exists():
            with fits.open(epath) as hl:
                err = hl[0].data.astype(np.float32)
        # no data: exactly 0 in both images (no NaN in these mosaics)
        bad = ~np.isfinite(sci) | (sci == 0)
        if err is not None:
            bad |= ~(err > 0)
        img = np.where(bad, 0.0, sci * k).astype(np.float32)
        jsig = None if err is None else np.where(bad, np.inf, err * k).astype(np.float32)
        return Tile(path.name, img, jsig, bad, wcs, np.nan)
    raise ValueError(f"unknown source {source.name}")


def background(img: np.ndarray, box: int = 128) -> np.ndarray:
    """A smooth sky level: clipped medians in boxes, smoothed and interpolated to every pixel.

    Parameters
    ----------
    img : numpy.ndarray
        NaN where there is no data.
    box : int, default 128
        Box size in pixels (much larger than galaxies, smaller than sky changes).

    Returns
    -------
    numpy.ndarray
        Same shape as ``img``.
    """
    ny, nx = img.shape
    gy, gx = -(-ny // box), -(-nx // box)
    pad = np.full((gy * box, gx * box), np.nan, np.float32)
    pad[:ny, :nx] = img
    blocks = pad.reshape(gy, box, gx, box).transpose(0, 2, 1, 3).reshape(gy, gx, -1)
    med = np.nanmedian(blocks, -1)
    mad = np.nanmedian(np.abs(blocks - med[..., None]), -1) * 1.4826
    clipped = np.where(np.abs(blocks - med[..., None]) < 3 * mad[..., None], blocks, np.nan)
    sky = np.nanmedian(clipped, -1)
    sky = np.where(np.isfinite(sky), sky, np.nanmedian(sky))
    sky = ndimage.median_filter(sky, 3, mode="nearest")
    yy = (np.arange(ny) + 0.5) / box - 0.5
    xx = (np.arange(nx) + 0.5) / box - 0.5
    return ndimage.map_coordinates(
        sky, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest"
    ).astype(np.float32)


# --------------------------------------------------------------------------------- cutting
def _jacobian(wcs: WCS, ra: float, dec: float) -> np.ndarray:
    """Pixels per arcsec: d(x, y) / d(east, north) at one position."""
    e = 1.0 / 3600.0
    c = np.cos(np.radians(dec))
    p = wcs.all_world2pix(np.array([[ra, dec], [ra + e / c, dec], [ra, dec + e]]), 0)
    return np.array([p[1] - p[0], p[2] - p[0]]).T  # columns: east, north


def aligned(jac: np.ndarray, scale: float, tol: float = 2e-3) -> bool:
    """True when a tile's pixels are north/east aligned with pixel size ``scale``.

    Parameters
    ----------
    jac : numpy.ndarray
        2x2 pixels per arcsec, from the tile's WCS.
    scale : float
        Stamp pixel size in arcsec.
    tol : float, default 2e-3
        Allowed mismatch (relative).

    Returns
    -------
    bool
    """
    j = jac * scale
    a = np.abs(j)
    diag = abs(a[0, 0] - 1) < tol and abs(a[1, 1] - 1) < tol and a[0, 1] < tol and a[1, 0] < tol
    swap = abs(a[0, 1] - 1) < tol and abs(a[1, 0] - 1) < tol and a[0, 0] < tol and a[1, 1] < tol
    return bool(diag or swap)


def cut_stamp(
    tile: Tile, ra: float, dec: float, pixels: int, scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[float, float], float]:
    """Cut one stamp (column = east, row = north) centred on a sky position.

    Parameters
    ----------
    tile : Tile
    ra, dec : float
        Degrees.
    pixels : int
        Stamp width and height.
    scale : float
        Stamp pixel size in arcsec.

    Returns
    -------
    image : numpy.ndarray
        ``(pixels, pixels)`` nJy per pixel (0 where bad).
    bad : numpy.ndarray
        Bad pixels (also everything off the tile).
    sigma : numpy.ndarray or None
        Noise per pixel, when the tile gives it.
    centre : tuple of float
        Where the position lands in the stamp (column, row), in pixels from the corner.
    edge : float
        Distance in pixels from the stamp's far corner to the tile edge (negative: the stamp
        goes off the tile).
    """
    jac = _jacobian(tile.wcs, ra, dec)
    x0, y0 = tile.wcs.all_world2pix([[ra, dec]], 0)[0]
    ny, nx = tile.image.shape
    half = (pixels - 1) / 2.0
    k = np.arange(pixels) - half  # offsets in stamp pixels
    ke, kn = np.meshgrid(k, k)  # [row, col]: col = east, row = north
    if aligned(jac, scale):
        js = np.rint(jac * scale).astype(int)
        xc, yc = int(np.rint(x0)), int(np.rint(y0))
        # integer pixel grid: the stamp centre falls half a pixel off for even sizes
        ke_i = np.arange(pixels) - pixels // 2
        ei, ni = np.meshgrid(ke_i, ke_i)
        xs = xc + js[0, 0] * ei + js[0, 1] * ni
        ys = yc + js[1, 0] * ei + js[1, 1] * ni
        inside = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
        xs_c, ys_c = np.clip(xs, 0, nx - 1), np.clip(ys, 0, ny - 1)
        img = np.where(inside, tile.image[ys_c, xs_c], 0.0)
        bad = ~inside | tile.bad[ys_c, xs_c]
        sig = None if tile.sigma is None else np.where(inside, tile.sigma[ys_c, xs_c], np.inf)
        # where the host lands, in stamp pixels (east, north) from the corner
        inv = np.linalg.inv(js.astype(float))
        de, dn = inv @ np.array([x0 - xc, y0 - yc])
        centre = (pixels // 2 + de, pixels // 2 + dn)
        edge = float(min(xs.min(), ys.min(), nx - 1 - xs.max(), ny - 1 - ys.max()))
    else:
        dx = jac[0, 0] * ke * scale + jac[0, 1] * kn * scale
        dy = jac[1, 0] * ke * scale + jac[1, 1] * kn * scale
        xs, ys = x0 + dx, y0 + dy
        coords = np.array([ys.ravel(), xs.ravel()])
        img = ndimage.map_coordinates(
            tile.spline(), coords, order=3, mode="constant", prefilter=False
        ).reshape(pixels, pixels)
        b = ndimage.map_coordinates(
            tile.bad.astype(np.float32), coords, order=1, mode="constant", cval=1.0
        ).reshape(pixels, pixels)
        bad = b > 0.01
        img = np.where(bad, 0.0, img)
        sig = None
        if tile.sigma is not None:  # the nearest pixel's noise (resampling hardly changes it)
            sig = ndimage.map_coordinates(
                tile.sigma, coords, order=0, mode="constant", cval=np.inf
            ).reshape(pixels, pixels)
            sig = np.where(bad, np.inf, sig)
        centre = (half, half)
        edge = float(min(xs.min(), ys.min(), nx - 1 - xs.max(), ny - 1 - ys.max()))
    return img.astype(np.float32), bad, sig, centre, edge


def robust_sigma(img: np.ndarray, bad: np.ndarray) -> float:
    """Background noise of a stamp from its outer pixels (median absolute deviation).

    Parameters
    ----------
    img : numpy.ndarray
    bad : numpy.ndarray

    Returns
    -------
    float
        nJy per pixel (NaN when too few good pixels).
    """
    p = img.shape[0]
    yy, xx = np.mgrid[:p, :p]
    r = np.hypot(xx - (p - 1) / 2, yy - (p - 1) / 2)
    v = img[(r > p / 4) & ~bad]
    if v.size < 50:
        return float("nan")
    # clip the bright tail (galaxies, stars) twice
    for _ in range(2):
        med = np.median(v)
        s = 1.4826 * np.median(np.abs(v - med))
        v = v[np.abs(v - med) < 3 * s] if s > 0 else v
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


# catalogue magnitude of the host used to check each tile's calibration (COSMOS2020 columns)
CATALOGUE_MAG = {
    "u": "cfht_u_mag_auto",
    "g": "hsc_g_mag_auto",
    "r": "hsc_r_mag_auto",
    "i": "hsc_i_mag_auto",
    "z": "hsc_z_mag_auto",
    "y": "hsc_y_mag_auto",
    # JWST: the nearest UltraVISTA bands (J at 1.25 µm, H at 1.65 µm). No catalogue band is
    # close to F277W or F444W, so those aren't checked.
    "F115W": "uvista_j_mag_auto",
    "F150W": "uvista_h_mag_auto",
}
APERTURE_RADIUS = 6.0  # arcsec: wide enough that the blur of any of these surveys hardly matters
SKY_RING = (9.0, 12.0)  # arcsec
CALIBRATOR_MAG = (17.0, 21.0)  # bright but not saturated
CALIBRATOR_MAX_FLUX_RADIUS = 10  # COSMOS2020 FLUX_RADIUS (0.15" pixels): compact hosts only


def aperture_flux(
    img: np.ndarray, bad: np.ndarray, centre: tuple[float, float], scale: float
) -> float:
    """Flux in a 6" radius around the host minus the median of a 9-12" ring.

    Used only to check calibration (``APER6_FLUX_NJY``, ``TILE_ZP_OFFSET``); the stamp must reach
    12" from the host.

    Parameters
    ----------
    img, bad : numpy.ndarray
        Stamp and its bad pixels.
    centre : tuple of float
        Host position (column, row) in pixels.
    scale : float
        Pixel size in arcsec.

    Returns
    -------
    float
        nJy (NaN if the aperture has bad pixels or the ring is off the stamp).
    """
    p = img.shape[0]
    yy, xx = np.mgrid[:p, :p]
    r = np.hypot(xx - centre[0], yy - centre[1]) * scale
    inner = r < APERTURE_RADIUS
    ring = (r > SKY_RING[0]) & (r < SKY_RING[1]) & ~bad
    if bad[inner].any() or ring.sum() < 20:
        return float("nan")
    return float((img[inner] - np.median(img[ring])).sum())


def _calibration_flux(tile: Tile, ra: float, dec: float, src: Source) -> float:
    """6" aperture flux of one host, from a stamp big enough for the sky ring."""
    p = int(np.ceil(2 * (SKY_RING[1] + 1) / src.pixel_scale))
    img, bad, _sig, centre, _edge = cut_stamp(tile, ra, dec, p, src.pixel_scale)
    return aperture_flux(img, bad, centre, src.pixel_scale)


# --------------------------------------------------------------------------------- workers
_JOB: dict = {}


def _init_worker(name: str, ra: np.ndarray, dec: np.ndarray, calib: np.ndarray) -> None:
    _JOB.update(source=SOURCES[name], ra=ra, dec=dec, calib=calib)


def _cut_tile(task: tuple[int, str]) -> tuple[int, list]:
    """Cut every host that falls on one tile (runs in a worker process)."""
    band_i, path = task
    src: Source = _JOB["source"]
    ra, dec = _JOB["ra"], _JOB["dec"]
    try:
        tile = read_tile(src, Path(path))
    except Exception as err:  # a broken download: skip the tile, report it
        return band_i, [("error", Path(path).name, repr(err))]
    ny, nx = tile.image.shape
    x, y = tile.wcs.all_world2pix(np.c_[ra, dec], 0).T
    m = np.flatnonzero((x > -10) & (x < nx + 10) & (y > -10) & (y < ny + 10))
    out = []
    for h in m:
        img, bad, sig, centre, edge = cut_stamp(
            tile, float(ra[h]), float(dec[h]), src.pixels, src.pixel_scale
        )
        if bad.mean() > 0.5:
            continue
        good = ~bad
        if sig is not None and good.any():
            s = float(np.median(sig[good]))
        else:
            s = robust_sigma(img, bad)
        psf = tile.psf_fwhm if np.isfinite(tile.psf_fwhm) else np.nan
        cbad = bool(
            bad[
                src.pixels // 2 - 2 : src.pixels // 2 + 3,
                src.pixels // 2 - 2 : src.pixels // 2 + 3,
            ].any()
        )
        out.append(
            (
                int(h),
                img,
                np.packbits(bad),
                s,
                robust_sigma(img, bad),
                psf,
                centre,
                edge,
                cbad,
                tile.name,
                _calibration_flux(tile, float(ra[h]), float(dec[h]), src)
                if _JOB["calib"][h, band_i]
                else float("nan"),
            )
        )
    return band_i, out


def add_real_host_images(
    dataset: Path,
    source: str,
    images: Path | None = None,
    jobs: int = 1,
    overwrite: bool = False,
    log: Callable[[str], object] = print,
) -> dict:
    """Cut real survey stamps of every host in a dataset (needs ``HOSTIMG`` already).

    Parameters
    ----------
    dataset : Path
        Dataset folder with ``HOSTIMG/`` (from ``elynx add-host-images``).
    source : str
        One of :data:`SOURCES`.
    images : Path, optional
        Folder with the downloaded tiles (default: ``ELYNX_HOST_IMAGE_SOURCES``, see
        ``elynx paths``).
    jobs : int, default 1
        Worker processes (each holds one tile in memory: up to ~1 GB for Pan-STARRS1, ~3 GB
        for a JWST mosaic).
    overwrite : bool, default False
        Replace this source's files if they exist.
    log : callable, default print

    Returns
    -------
    dict
        Counts and timings (also written to ``HOSTIMG/real_<source>.json``).
    """
    t0 = time.time()
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; choose from {sorted(SOURCES)}")
    src = SOURCES[source]
    if images is None:
        from elynx import HOST_IMAGE_SOURCES_DIR

        images = HOST_IMAGE_SOURCES_DIR
    hdir = Path(dataset) / "HOSTIMG"
    if not (hdir / "hosts.parquet").exists():
        raise FileNotFoundError(f"{hdir} has no hosts.parquet: run `elynx add-host-images` first")
    stem = f"real_{src.name}"
    if (hdir / f"{stem}.npy").exists() and not overwrite:
        raise FileExistsError(f"{hdir / stem}.npy exists; pass --overwrite to replace it")
    cat_cols = {b: CATALOGUE_MAG.get(b) for b in src.bands}
    hosts = pd.read_parquet(
        hdir / "hosts.parquet",
        columns=["HOST_INDEX", "ra", "dec", "flux_radius"]
        + sorted({c for c in cat_cols.values() if c}),
    )
    n, nb, p = len(hosts), len(src.bands), src.pixels
    tiles = list_tiles(src, Path(images))
    n_tiles = sum(len(v) for v in tiles.values())
    if n_tiles == 0:
        raise FileNotFoundError(f"no {src.name} tiles in {Path(images) / src.folder}")
    log(f"  {n} hosts, {n_tiles} {src.name} tiles in {nb} bands")

    tmp = {k: hdir / f"{stem}.tmp.{k}" for k in ("npy", "mask.npy")}
    stamps = np.lib.format.open_memmap(tmp["npy"], "w+", np.float16, (n, nb, p, p))
    masks = np.lib.format.open_memmap(tmp["mask.npy"], "w+", np.uint8, (n, nb, p * p // 8))
    peak = np.zeros((n, nb))
    sigma = np.full((n, nb), np.nan)
    sigma_bg = np.full((n, nb), np.nan)
    psf = np.full((n, nb), np.nan)
    cx = np.full((n, nb), np.nan)
    cy = np.full((n, nb), np.nan)
    edge = np.full((n, nb), -np.inf)
    cbad = np.zeros((n, nb), bool)
    tile_name = np.full((n, nb), "", dtype=object)
    apflux = np.full((n, nb), np.nan)
    errors = []
    tasks = [(bi, str(f)) for bi, b in enumerate(src.bands) for f in tiles[b]]
    ra, dec = hosts.ra.to_numpy(), hosts.dec.to_numpy()
    calib = np.zeros((n, nb), bool)
    for bi, b in enumerate(src.bands):
        col = cat_cols[b]
        if col:
            m = hosts[col].to_numpy()
            calib[:, bi] = (
                (m > CALIBRATOR_MAG[0])
                & (m < CALIBRATOR_MAG[1])
                & (hosts.flux_radius.to_numpy() < CALIBRATOR_MAX_FLUX_RADIUS)
            )
    done = 0
    init = (src.name, ra, dec, calib)
    with get_context("spawn").Pool(max(1, jobs), _init_worker, init) as pool:
        for bi, res in pool.imap_unordered(_cut_tile, tasks):
            for r in res:
                if r[0] == "error":
                    errors.append(r[1:])
                    continue
                h, img, mbits, s, sbg, pf, centre, e, cb, tname, ap = r
                if e <= edge[h, bi]:  # keep the tile where the stamp sits furthest inside
                    continue
                pk = float(np.max(np.abs(img))) or 1.0
                stamps[h, bi] = (img / pk).astype(np.float16)
                masks[h, bi] = mbits
                peak[h, bi], sigma[h, bi], sigma_bg[h, bi], psf[h, bi] = pk, s, sbg, pf
                cx[h, bi], cy[h, bi], edge[h, bi], cbad[h, bi] = centre[0], centre[1], e, cb
                tile_name[h, bi] = tname
                apflux[h, bi] = ap
            done += 1
            if done % max(1, len(tasks) // 10) == 0:
                log(f"  tiles: {done}/{len(tasks)} ({time.time() - t0:.0f} s)")
    for bi, b in enumerate(src.bands):
        miss = np.isnan(psf[:, bi]) & (peak[:, bi] > 0)
        psf[miss, bi] = src.typical_psf_fwhm.get(b, np.nan)
    stamps.flush()
    masks.flush()
    del stamps, masks

    has = peak > 0
    rows = []
    for bi, b in enumerate(src.bands):
        rows.append(
            pd.DataFrame(
                {
                    "HOST_INDEX": hosts.HOST_INDEX.to_numpy(),
                    "BAND": b,
                    "HAS_IMAGE": has[:, bi],
                    "PEAK_NJY": peak[:, bi],
                    "SIGMA_NJY": sigma[:, bi],
                    "SIGMA_BG_NJY": sigma_bg[:, bi],
                    "PSF_FWHM_ARCSEC": psf[:, bi],
                    "CENTRE_X": cx[:, bi],
                    "CENTRE_Y": cy[:, bi],
                    "EDGE_PIXELS": np.where(has[:, bi], edge[:, bi], np.nan),
                    "CENTRE_BAD": cbad[:, bi],
                    "TILE": tile_name[:, bi].astype(str),
                    "APER6_FLUX_NJY": apflux[:, bi],
                }
            )
        )
    table = pd.concat(rows, ignore_index=True)
    table["TILE_ZP_OFFSET"] = np.nan
    offsets = {}
    for b in src.bands:
        col = cat_cols[b]
        if not col:
            continue
        sel = table.BAND == b
        t = table[sel]
        # flux ratio (measured / catalogue), so noisy negative fluxes count too; as a magnitude
        ratio = t.APER6_FLUX_NJY.to_numpy() / (3631e9 * 10 ** (-0.4 * hosts[col].to_numpy()))
        ok = np.isfinite(ratio)
        med = pd.Series(ratio[ok]).groupby(t.TILE.to_numpy()[ok]).median()
        per = pd.Series(-2.5 * np.log10(med.where(med > 0).to_numpy()), index=med.index)
        table.loc[sel.to_numpy(), "TILE_ZP_OFFSET"] = t.TILE.map(per.to_dict()).to_numpy()
        m_all = float(np.median(ratio[ok])) if ok.any() else float("nan")
        offsets[b] = {
            "catalogue": col,
            "median": -2.5 * float(np.log10(m_all)) if m_all > 0 else None,
            "tile_spread": float(per.std()) if len(per) > 1 else None,
            "n": int(ok.sum()),
        }
    table.to_parquet(hdir / f"{stem}.tmp.parquet", index=False)
    summary = {
        "version": VERSION,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": src.name,
        "title": src.title,
        "credit": src.credit,
        "bands": list(src.bands),
        "pivot_nm": list(src.pivot_nm),
        "pixel_scale_arcsec": src.pixel_scale,
        "pixels": p,
        "units": "nJy per pixel = stored value x PEAK_NJY",
        "orientation": "column = east, row = north",
        "n_hosts": n,
        "hosts_with_image": {b: int(has[:, bi].sum()) for bi, b in enumerate(src.bands)},
        "median_sigma_njy": {
            b: float(np.nanmedian(sigma[has[:, bi], bi])) for bi, b in enumerate(src.bands)
        },
        "median_psf_fwhm_arcsec": {
            b: float(np.nanmedian(psf[has[:, bi], bi])) for bi, b in enumerate(src.bands)
        },
        "tiles": n_tiles,
        "tile_errors": [list(e) for e in errors],
        "aperture_vs_catalogue_mag": offsets,
        "seconds": round(time.time() - t0, 1),
    }
    (hdir / f"{stem}.tmp.json").write_text(json.dumps(summary, indent=1))
    for k in ("npy", "mask.npy", "parquet", "json"):
        os.replace(
            hdir / f"{stem}.tmp.{k}", hdir / f"{stem}.{k}" if k != "npy" else hdir / f"{stem}.npy"
        )
    meta_file = Path(dataset) / "A_DATASET.json"
    meta = json.loads(meta_file.read_text())
    meta.setdefault("real_host_images", []).append(
        {k: summary[k] for k in ("version", "made", "source", "n_hosts")}
    )
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    with open(Path(dataset) / "A_HISTORY.TXT", "a") as fh:
        fh.write(
            f"{summary['made']} add-real-host-images --source {src.name}: "
            f"{summary['hosts_with_image']} hosts with images (HOSTIMG/{stem}.*)\n"
        )
    log(
        f"  done in {summary['seconds']:.0f} s; hosts with an image: {summary['hosts_with_image']}"
    )
    if errors:
        log(f"  {len(errors)} tiles could not be read: {errors[:3]}")
    recipe.record_done(
        dataset,
        "real_host_images",
        {
            "source": source,
            "images": images,
            "overwrite": overwrite,
            "hosts_with_image": summary["hosts_with_image"],
        },  # fmt: skip
        log=log,
    )
    return summary


__all__ = [
    "SOURCES",
    "Source",
    "Tile",
    "add_real_host_images",
    "aligned",
    "cut_stamp",
    "list_tiles",
    "read_tile",
    "robust_sigma",
]
