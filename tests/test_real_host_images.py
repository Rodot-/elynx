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
