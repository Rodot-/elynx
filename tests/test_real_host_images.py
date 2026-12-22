"""Cutting real survey stamps (elynx.real_host_images) from made-up tiles with known galaxies."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.wcs import WCS

from elynx.real_host_images import Tile, aligned, aperture_flux, cut_stamp, robust_sigma

RA0, DEC0, PIX = 150.0, 2.0, 0.25


def _tile(cd: np.ndarray, n: int = 200, seed: int = 0) -> Tile:
    """A tile with a galaxy at (RA0, DEC0) and a fainter one 2" east of it."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = [n / 2 + 0.3, n / 2 - 0.2]  # host off the pixel grid
    w.wcs.cd = cd * PIX / 3600
    img = np.random.default_rng(seed).normal(0, 1.0, (n, n)).astype(np.float32)
    yy, xx = np.mgrid[:n, :n]
    for de, amp in ((0.0, 100.0), (2.0, 40.0)):
        ra = RA0 + de / 3600 / np.cos(np.radians(DEC0))
        x, y = w.all_world2pix([[ra, DEC0]], 0)[0]
        img += amp * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 2.0**2)
    return Tile("t", img, None, np.zeros((n, n), bool), w, 1.0)


@pytest.mark.parametrize(
    "cd, is_aligned",
    [
        (np.array([[-1.0, 0.0], [0.0, 1.0]]), True),  # east to the left, like Legacy Surveys
        (np.array([[0.0, 1.0], [1.0, 0.0]]), True),  # swapped axes, like SDSS (no tilt)
        (np.array([[-0.03, 1.0], [1.0, 0.03]]), False),  # SDSS with its 1.5 degree tilt
        (np.array([[-0.9397, 0.3420], [0.3420, 0.9397]]), False),  # COSMOS-Web: 20 degrees
    ],
)
def test_host_in_the_middle_and_neighbour_to_the_east(cd, is_aligned):
    t = _tile(cd)
    p = 32
    from elynx.real_host_images import _jacobian

    assert aligned(_jacobian(t.wcs, RA0, DEC0), PIX) is is_aligned
    img, bad, sig, centre, edge = cut_stamp(t, RA0, DEC0, p, PIX)
    assert img.shape == (p, p) and not bad.any() and edge > 0
    # light-weighted centre of the host = the stored centre
    yy, xx = np.mgrid[:p, :p]
    near = np.hypot(xx - centre[0], yy - centre[1]) < 4
    w = np.clip(img, 0, None) * near
    assert (w * xx).sum() / w.sum() == pytest.approx(centre[0], abs=0.15)
    assert (w * yy).sum() / w.sum() == pytest.approx(centre[1], abs=0.15)
    # the neighbour 2" east is 8 pixels to the right (column = east), not to the left
    c, r = int(round(centre[0])), int(round(centre[1]))
    assert img[r, c + 8] > 20 > img[r, c - 8]


def test_stamp_off_the_tile_edge_is_marked_bad():
    t = _tile(np.array([[-1.0, 0.0], [0.0, 1.0]]), n=40)
    img, bad, sig, centre, edge = cut_stamp(t, RA0, DEC0, 64, PIX)
    assert edge < 0 and bad[0, 0] and bad.any() and not bad[32, 32]
    assert img[bad].sum() == 0


def test_aperture_flux_and_noise():
    t = _tile(np.array([[-1.0, 0.0], [0.0, 1.0]]))
    img, bad, sig, centre, edge = cut_stamp(t, RA0, DEC0, 104, PIX)
    f = aperture_flux(img, bad, centre, PIX)
    # both Gaussians (sigma 2 px) lie well inside 6"
    assert f == pytest.approx((100.0 + 40.0) * 2 * np.pi * 4, rel=0.05)
    assert robust_sigma(img, bad) == pytest.approx(1.0, rel=0.15)
    # a stamp too small for the sky ring gives no answer
    small, sb, _, c2, _ = cut_stamp(t, RA0, DEC0, 32, PIX)
    assert np.isnan(aperture_flux(small, sb, c2, PIX))


def test_resampled_stamp_keeps_the_noise():
    """A tilted tile with a noise image: the stamp's noise is the nearest pixel's (#25)."""
    t = _tile(np.array([[-0.9397, 0.3420], [0.3420, 0.9397]]))
    t.sigma = np.full(t.image.shape, 2.5, np.float32)
    t.bad[:, :60] = True  # a strip without data
    t.image[t.bad] = 0.0
    img, bad, sig, centre, edge = cut_stamp(t, RA0, DEC0, 120, PIX)
    assert sig is not None and bad.any() and (~bad).any()
    assert np.all(sig[~bad] == 2.5) and np.all(np.isinf(sig[bad]))


def test_jwst_tiles_found_and_read_in_njy(tmp_path):
    """COSMOS-Web mosaics: MJy/sr to nJy per pixel, no-data pixels (0) bad, error image used."""
    from astropy.io import fits

    from elynx.real_host_images import SOURCES, _jacobian, list_tiles, read_tile

    src = SOURCES["jwst"]
    d = tmp_path / src.folder
    (d / "done").mkdir(parents=True)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [RA0, DEC0], [20, 20]
    w.wcs.cdelt = [0.06 / 3600, 0.06 / 3600]
    w.wcs.pc = [[-0.9397, 0.3420], [0.3420, 0.9397]]
    h = w.to_header()
    h["BUNIT"], h["PIXAR_SR"] = "MJy/sr", 8.46159499407524e-14
    sci = np.full((40, 40), 0.01, ">f4")
    sci[:, :5] = 0.0  # outside the survey
    err = np.where(sci == 0, 0.0, 0.002).astype(">f4")
    stem = "mosaic_nircam_f150w_COSMOS-Web_60mas_A1_v1.0"
    fits.PrimaryHDU(sci, h).writeto(d / f"{stem}_sci.fits.gz")
    fits.PrimaryHDU(err, h).writeto(d / f"{stem}_err.fits.gz")
    (d / "done" / f"{stem}_sci.fits.gz").touch()  # the download's markers are not tiles
    tiles = list_tiles(src, tmp_path)
    assert tiles["F150W"] == [d / f"{stem}_sci.fits.gz"] and tiles["F115W"] == []
    t = read_tile(src, tiles["F150W"][0])
    k = 8.46159499407524e-14 * 1e15  # nJy per pixel per MJy/sr
    assert t.image[10, 10] == pytest.approx(0.01 * k, rel=1e-5)
    assert t.sigma is not None and t.sigma[10, 10] == pytest.approx(0.002 * k, rel=1e-5)
    assert t.bad[:, :5].all() and not t.bad[:, 5:].any() and np.all(t.image[:, :5] == 0)
    assert np.isnan(t.psf_fwhm)  # filled in later from src.typical_psf_fwhm
    assert not aligned(_jacobian(t.wcs, RA0, DEC0), src.pixel_scale)  # 20 degrees: resampled
