"""Host-galaxy reference images (elynx_data.host_images), on a small made-up HOSTIMG folder."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from elynx_data.host_images import (  # noqa: E402
    SED_BANDS,
    HostImages,
    band_magnitudes,
    noise_sigma_per_pixel,
    render,
)
from elynx_data.surveycard import SurveyCard  # noqa: E402

N = 128
SCALE = 0.03


def gaussian_stamp(sx: float, sy: float) -> np.ndarray:
    """An elliptical Gaussian galaxy (sigmas in arcsec), long along x (east) when sx > sy."""
    j = (np.arange(N) - (N - 1) / 2) * SCALE
    return np.exp(-0.5 * ((j[None, :] / sx) ** 2 + (j[:, None] / sy) ** 2))


@pytest.fixture
def hostimg(tmp_path):
    d = tmp_path / "HOSTIMG"
    d.mkdir()
    stamps = np.stack([gaussian_stamp(0.3, 0.1), gaussian_stamp(0.2, 0.2)]).astype(np.float16)
    for k in ("hst", "sersic"):
        np.save(d / f"stamps_{k}.npy", stamps)
    sums = stamps.astype(np.float64).sum((1, 2))
    hosts = pd.DataFrame(
        {
            "HOST_INDEX": [0, 1],
            "HOSTGAL_OBJID": [10, 11],
            "GALSIM_INDEX": [5, 5],
            "PIXEL_SCALE_ARCSEC": [SCALE, SCALE],
            "REF_PSF_FWHM_ARCSEC": [0.0, 0.0],
            "STAMP_SUM_HST": sums,
            "STAMP_SUM_SERSIC": sums,
        }
    )
    for c in SED_BANDS:
        hosts[c] = [22.0, 21.0]
    objects = pd.DataFrame(
        {
            "CLASS": ["A", "A", "B", "B"],
            "SNID": ["1", "2", "3", "4"],
            "HOST_INDEX": [0, 0, 1, -1],
            "SCALE": [1.0, 1.0, 2.0, np.nan],
            "DMAG": [0.0, 0.5, 0.0, np.nan],
            "OFFSET_EAST": [0.0, 0.5, 0.0, np.nan],
            "OFFSET_NORTH": [0.0, 0.0, 0.3, np.nan],
            "ANGLE_DEG": [0.0, 90.0, 0.0, np.nan],
            "FIT_HST": [1.0, 0.1, 0.5, np.nan],
            "FIT_SERSIC": [1.0, 0.1, 0.5, np.nan],
        }
    )
    hosts.to_parquet(d / "hosts.parquet")
    objects.to_parquet(d / "objects.parquet")
    return HostImages(tmp_path)


def test_rows_and_groups(hostimg):
    rows = hostimg.rows(["2", "3", "4", "9"])
    assert rows.tolist() == [1, 2, 3, -1]
    assert hostimg.groups(np.array([0, 1, 2, 3]), by="host").tolist() == [0, 0, 1, -1]
    # both hosts use the same HST picture: one group, so they stay in one split part
    assert hostimg.groups(np.array([0, 1, 2, 3])).tolist() == [5, 5, 5, -1]


def test_total_flux_matches_the_host_magnitude(hostimg):
    for card in ("LSST", "EUCLID", "ZTF"):
        out = hostimg.draw([0, 1, 2], card, pixels=128, centre="host", noise=False)
        tot = out["noiseless"].sum((-1, -2)).numpy()
        want = 10 ** (-0.4 * (np.array([22.0, 22.5, 21.0]) - 31.4))
        np.testing.assert_allclose(tot, want[:, None] * np.ones_like(tot), rtol=2e-3)


def test_size_is_the_blur_added_in_quadrature(hostimg):
    # round galaxy, sigma 0.2", drawn with Euclid VIS (FWHM 0.17", 0.1" pixels)
    c = SurveyCard.load("EUCLID")
    out = hostimg.draw([2], c, bands=["VIS"], pixels=96, centre="host", noise=False)
    im = out["noiseless"][0, 0].numpy()
    j = (np.arange(96) - 47.5) * 0.1
    var = (im.sum(0) * j**2).sum() / im.sum()
    psf, pix = c.band_value("VIS", "psf_fwhm_arcsec"), 0.1
    want = (0.2 * 2.0) ** 2 + (psf / 2.3548) ** 2 + pix**2 / 12 + pix**2 / 12
    # SCALE = 2 doubles the galaxy size; the last term is the pixel grid's own width
    assert var == pytest.approx(want, rel=0.03)


def test_rotation_turns_east_toward_north(hostimg):
    out = hostimg.draw([0, 1], "EUCLID", bands=["VIS"], pixels=64, centre="host", noise=False)
    j = np.arange(64) - 31.5

    def spread(im):  # second moments along columns (east) and rows (north)
        return (im.sum(0) * j**2).sum() / im.sum(), (im.sum(1) * j**2).sum() / im.sum()

    ax, ay = spread(out["noiseless"][0, 0].numpy())
    bx, by = spread(out["noiseless"][1, 0].numpy())
    # unturned: long toward the east; turned 90 degrees: long toward the north
    assert ax > 2 * ay
    assert by > 2 * bx
    assert bx == pytest.approx(ay, rel=0.02)


def test_object_centred_images_put_the_host_at_minus_the_offset(hostimg):
    out = hostimg.draw([1], "EUCLID", bands=["VIS"], pixels=64, noise=False)
    im = out["noiseless"][0, 0].numpy()
    j = np.arange(64) - 31.5
    cx = (im.sum(0) * j).sum() / im.sum() * 0.1
    cy = (im.sum(1) * j).sum() / im.sum() * 0.1
    assert cx == pytest.approx(-0.5, abs=0.01)
    assert cy == pytest.approx(0.0, abs=0.01)


def test_no_host_gives_an_empty_image_and_noise_has_the_card_depth(hostimg):
    g = torch.Generator().manual_seed(3)
    out = hostimg.draw([3, -1], "LSST", bands=["r"], pixels=64, generator=g)
    assert not out["has_host"].any()
    assert float(out["noiseless"].abs().max()) == 0.0
    sig = float(out["noise_sigma"][0])
    assert float(out["image"].std()) == pytest.approx(sig, rel=0.05)
    c = SurveyCard.load("LSST")
    want = noise_sigma_per_pixel(
        c.band_value("r", "depth_5sigma_mag") + 1.25,
        c.band_value("r", "psf_fwhm_arcsec"),
        c.band_value("r", "pixel_scale_arcsec"),
    )
    assert sig == pytest.approx(want)


def test_noise_sigma_gives_the_depth():
    # 5 sigma over the PSF's noise-equivalent area = the depth's flux
    s = noise_sigma_per_pixel(25.0, 1.0, 0.2)
    n_eff = 4 * math.pi * (1.0 / 2.3548) ** 2 / 0.2**2
    assert 5 * s * math.sqrt(n_eff) == pytest.approx(10 ** (-0.4 * (25.0 - 31.4)), rel=1e-3)


def test_band_magnitudes_interpolate_in_log_wavelength():
    m = np.array([[20.0, 21, 22, 23, 24, 25, 26, 27, 28, 29]])
    lam = np.array(list(SED_BANDS.values()))
    np.testing.assert_allclose(band_magnitudes(m, np.array([0.5]), lam), m + 0.5)
    # beyond the reddest band: flat
    assert band_magnitudes(m, np.zeros(1), np.array([40000.0]))[0, 0] == 29.0
    # missing bands are skipped
    m2 = m.copy()
    m2[0, 3] = np.nan
    mid = np.sqrt(lam[2] * lam[4])
    assert band_magnitudes(m2, np.zeros(1), np.array([mid]))[0, 0] == pytest.approx(23.0)


def test_render_runs_on_the_gpu_when_there_is_one(hostimg):
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    cpu = hostimg.draw([0, 1, 2], "LSST", noise=False)["noiseless"]
    gpu = hostimg.draw([0, 1, 2], "LSST", noise=False, device="cuda")["noiseless"].cpu()
    torch.testing.assert_close(cpu, gpu, rtol=1e-4, atol=1e-6 * float(cpu.abs().max()))


def test_render_conserves_flux_for_any_angle():
    st = torch.tensor(gaussian_stamp(0.3, 0.1), dtype=torch.float32)[None].repeat(4, 1, 1)
    one = torch.ones(4)
    im = render(
        st,
        one * SCALE,
        one * 0.0,
        torch.tensor([0.0, 30.0, 45.0, 200.0]),
        torch.zeros(4, 2),
        64,
        one * 0.2,
        one * 0.8,
        st.sum((1, 2)),
    )
    torch.testing.assert_close(im.sum((1, 2)), one, rtol=2e-3, atol=0)


class _FakeDataset:
    surveys = ["LSST", "EUCLID"]

    def __init__(self):
        self.batch_info = {"cards": {s: SurveyCard.load(s) for s in self.surveys}}

    def keys(self, index):
        snids = ["1", "2", "3", "4"]
        return [("D", snids[int(i)]) for i in index]


class _FakeLoader:
    def __init__(self, batches):
        self.dataset, self.batches = _FakeDataset(), batches
        self.epoch = 0

        class _S:
            skip = 0

        self.sampler = _S()

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        for b in self.batches:
            yield dict(b)


def test_loader_adds_images_for_each_survey(hostimg):
    from elynx_data.host_images import HostImageLoader

    ld = _FakeLoader([{"index": torch.tensor([0, 2, 3])}])
    loader = HostImageLoader(ld, {"D": hostimg}, pixels=32, seed=1)
    b = next(iter(loader))
    assert b["host_image"]["LSST"].shape == (3, 6, 32, 32)
    assert b["host_image"]["EUCLID"].shape == (3, 4, 32, 32)
    assert b["has_host"].tolist() == [True, True, False]
    # the same seed, epoch and batch give the same images
    b2 = next(iter(HostImageLoader(ld, {"D": hostimg}, pixels=32, seed=1)))
    torch.testing.assert_close(b["host_image"]["LSST"], b2["host_image"]["LSST"])
    with pytest.raises(ValueError):
        HostImageLoader(ld, hostimg, surveys=["NOPE"])


def test_augmentation_turns_all_surveys_the_same_way(hostimg):
    from elynx_data.host_images import HostImageLoader

    ld = _FakeLoader([{"index": torch.tensor([1] * 16)}])
    plain = next(iter(HostImageLoader(ld, hostimg, pixels=32, noise=False, augment=False)))
    aug = next(iter(HostImageLoader(ld, hostimg, pixels=32, noise=False, seed=5)))
    a, e = aug["host_image"]["LSST"][:, 0], aug["host_image"]["EUCLID"][:, 0]
    p, pe = plain["host_image"]["LSST"][0, 0], plain["host_image"]["EUCLID"][0, 0]
    seen = 0
    for i in range(16):
        # find the turn/flip that maps the plain LSST image to this one; Euclid must match it
        for flip in (False, True):
            for q in range(4):
                x = torch.rot90(p.flip(-1) if flip else p, q, (-2, -1))
                if torch.allclose(x, a[i], atol=1e-3 * float(p.max())):
                    y = torch.rot90(pe.flip(-1) if flip else pe, q, (-2, -1))
                    torch.testing.assert_close(y, e[i], rtol=0, atol=1e-4 * float(pe.max()))
                    seen += 1
    assert seen >= 16


# ---------------------------------------------------------------- real survey stamps
P0, PIX = 16, 0.25


def _add_real(hostimg, name="fake"):
    """Write a made-up real_<name> source: host 0 has a point at the centre, host 1 none."""
    import json

    d = hostimg.path
    st = np.zeros((2, 2, P0, P0), np.float16)
    st[0, :, P0 // 2, P0 // 2] = 1.0  # bright pixel at the host
    st[1] = 0.25
    np.save(d / f"real_{name}.npy", st)
    mask = np.zeros((2, 2, P0, P0), bool)
    mask[1, 1, 0, 0] = True
    np.save(d / f"real_{name}.mask.npy", np.packbits(mask.reshape(2, 2, -1), axis=-1))
    rows = []
    for b in ("g", "r"):
        rows.append(
            pd.DataFrame(
                {
                    "HOST_INDEX": [0, 1],
                    "BAND": b,
                    "HAS_IMAGE": [True, b == "g"],
                    "PEAK_NJY": [100.0, 8.0],
                    "SIGMA_NJY": [2.0, 3.0],
                    "PSF_FWHM_ARCSEC": [1.0, 1.1],
                    "CENTRE_X": [P0 // 2 + 0.0, P0 // 2 + 0.0],
                    "CENTRE_Y": [P0 // 2 + 0.0, P0 // 2 + 0.0],
                }
            )
        )
    pd.concat(rows).to_parquet(d / f"real_{name}.parquet")
    meta = {"bands": ["g", "r"], "pixels": P0, "pixel_scale_arcsec": PIX, "pivot_nm": [480, 620]}
    (d / f"real_{name}.json").write_text(json.dumps(meta))
    return HostImages(d)


def test_real_stamps_keep_their_pixels_and_scale_by_dmag(hostimg):
    h = _add_real(hostimg)
    assert h.real_sources == ["fake"]
    out = h.draw_real([0, 1], "fake", centre="host")
    img = out["image"].numpy()
    assert img.shape == (2, 2, P0, P0)
    assert img[0, 0, P0 // 2, P0 // 2] == pytest.approx(100.0)
    # object 2 is 0.5 mag fainter than its catalogue host
    assert img[1, 0, P0 // 2, P0 // 2] == pytest.approx(100.0 * 10 ** (-0.2), rel=1e-3)
    assert out["noise_sigma"][1, 0] == pytest.approx(2.0 * 10 ** (-0.2), rel=1e-3)
    np.testing.assert_allclose(out["object_pixel"][1, 0].numpy(), [P0 // 2 + 0.5 / PIX, P0 // 2])


def test_real_stamps_centred_on_the_object_shift_the_host_west(hostimg):
    h = _add_real(hostimg)
    out = h.draw_real([1], "fake", centre="object")  # 0.5" east = 2 pixels
    img = out["image"][0, 0].numpy()
    r, c = np.unravel_index(np.argmax(img), img.shape)
    assert (r, c) == (P0 // 2, P0 // 2 - 2)
    # the window reaches past the stored stamp on the east side: those pixels are bad
    assert out["bad"][0, 0, :, -1].all()
    assert not out["bad"][0, 0, :, 0].any()


def test_real_stamps_missing_host_or_band_are_empty_and_bad(hostimg):
    h = _add_real(hostimg)
    out = h.draw_real([2, 3], "fake", centre="host")
    assert out["has_image"].tolist() == [[True, False], [False, False]]
    assert out["bad"][0, 1].all() and out["bad"][1].all()
    assert float(out["image"][1].abs().sum()) == 0.0
    assert out["bad"][0, 0, 0, 0].item() is False  # host 1 band g: its mask is clear
    with pytest.raises(FileNotFoundError):
        h.draw_real([0], "nope")


def test_loader_adds_real_images_only(hostimg):
    from elynx_data.host_images import HostImageLoader

    h = _add_real(hostimg)
    ld = _FakeLoader([{"index": torch.tensor([0, 2, 3])}])
    b = next(iter(HostImageLoader(ld, {"D": h}, surveys=[], real=["fake"], pixels=8)))
    assert b["host_image"] == {}
    assert b["host_image_real"]["fake"].shape == (3, 2, 8, 8)
    assert b["host_noise_real"]["fake"].shape == (3, 2)
    assert b["has_host"].tolist() == [True, True, False]
    with pytest.raises(ValueError):
        HostImageLoader(ld, h, surveys=[], real=["nope"])


def _write_hostsed(tmp_path, snids, mags, wave):
    """A HOSTSED file with flat f_nu spectra (one AB magnitude each; NaN: no host)."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    fnu = np.array([np.full(len(wave), 10 ** (-0.4 * (m - 23.9))) for m in mags], np.float32)
    table = pa.table(
        {
            "SNID": pa.array(snids),
            "FNU_UJY": pa.FixedSizeListArray.from_arrays(
                pa.array(fnu.reshape(-1), type=pa.float32()), len(wave)
            ),
        }
    )
    meta = {"wave_angstrom": [float(x) for x in wave]}
    table = table.replace_schema_metadata({b"elynx_hostsed": json.dumps(meta).encode()})
    d = tmp_path / "X_A" / "parquet"
    d.mkdir(parents=True)
    pq.write_table(table, d / "X_A-0001_HOSTSED.parquet")


def test_spectrum_band_magnitudes_flat_and_limits():
    from elynx_data.host_images import spectrum_band_magnitudes

    wave = np.geomspace(1000.0, 50000.0, 250)
    fnu = np.full((2, len(wave)), 10 ** (-0.4 * (20.0 - 23.9)))
    fnu[1] = np.nan
    w = np.linspace(4000, 5500, 200)
    curve = np.c_[w, np.ones_like(w)]
    m = spectrum_band_magnitudes(fnu, wave, curve)
    assert np.isclose(m[0], 20.0, atol=1e-6) and np.isnan(m[1])
    # f_nu proportional to wavelength: the photon-weighted mean over the band
    slope = (wave / 5000.0)[None, :] * 10 ** (-0.4 * (20.0 - 23.9))
    k = 1 / w
    expect = 20.0 - 2.5 * np.log10(np.trapezoid(w / 5000.0 * k, w) / np.trapezoid(k, w))
    assert np.isclose(spectrum_band_magnitudes(slope, wave, curve)[0], expect, atol=2e-3)
    # half the band past the end: no magnitude; a sliver past it: allowed
    far = np.c_[np.linspace(40000, 60000, 200), np.ones(200)]
    assert np.isnan(spectrum_band_magnitudes(fnu[:1], wave, far)[0])
    edge = np.c_[np.linspace(40000, 50100, 200), np.ones(200)]
    assert np.isclose(spectrum_band_magnitudes(fnu[:1], wave, edge)[0], 20.0, atol=1e-6)


def test_brightness_from_spectra(hostimg, tmp_path):
    """With HOSTSED files, totals follow the spectra; 'catalogue' gives the old values."""
    # no spectra yet: "auto" is the catalogue, "spectrum" says what to run
    assert not hostimg.has_spectra
    with pytest.raises(FileNotFoundError):
        hostimg.draw([0], "LSST", band_flux="spectrum")
    wave = np.geomspace(1000.0, 50000.0, 250)
    # object 1 has no spectrum (left out), object 3 has a NaN spectrum: both use the catalogue
    _write_hostsed(tmp_path, ["2", "3"], [19.0, np.nan], wave)
    hi = HostImages(tmp_path)
    assert hi.has_spectra
    old = 10 ** (-0.4 * (np.array([22.0, 22.5, 21.0]) - 31.4))
    new = 10 ** (-0.4 * (np.array([22.0, 19.0, 21.0]) - 31.4))
    for how, want in (("auto", new), ("spectrum", new), ("catalogue", old)):
        out = hi.draw([0, 1, 2], "LSST", pixels=128, centre="host", noise=False, band_flux=how)
        tot = out["noiseless"].sum((-1, -2)).numpy()
        np.testing.assert_allclose(tot, want[:, None] * np.ones_like(tot), rtol=2e-3)
    with pytest.raises(ValueError):
        hi.draw([0], "LSST", band_flux="sed")


def _add_bulge(tmp_path, wave, bulge_mag_blue, bulge_mag_red):
    """A bulge+disk galaxy for host 1: a small round bulge in a wide disk, and bulge files.

    Host 1's stamp becomes bulge (sigma 0.06") + disk (sigma 0.3"), half and half in the
    stamp; its bulge spectrum runs from ``bulge_mag_blue`` at 1000 A to ``bulge_mag_red`` at
    5 um (linear in log wavelength). Host 0 has no usable fit.
    """
    import json

    d = tmp_path / "HOSTIMG"
    bulge = gaussian_stamp(0.06, 0.06)
    disk = gaussian_stamp(0.3, 0.3)
    bulge *= disk.sum() / bulge.sum()
    tot = bulge + disk
    st = np.load(d / "stamps_hst.npy")
    st[1] = (tot / tot.max()).astype(np.float16)
    for k in ("hst", "sersic"):
        np.save(d / f"stamps_{k}.npy", st)
    share = np.zeros_like(st)
    share[1] = (bulge / tot).astype(np.float16)
    np.save(d / "bulge_share.npy", share)
    hosts = pd.read_parquet(d / "hosts.parquet")
    sums = st.astype(np.float64).sum((1, 2))
    hosts["STAMP_SUM_HST"] = sums
    hosts["STAMP_SUM_SERSIC"] = sums
    hosts.to_parquet(d / "hosts.parquet")
    bsum = (st.astype(np.float64) * share.astype(np.float64)).sum((1, 2))
    pd.DataFrame(
        {
            "HOST_INDEX": [0, 1],
            "HAS_BULGE": [False, True],
            "BULGE_FRAC_F814W": [np.nan, 0.5],
            "BULGE_SUM_HST": bsum,
            "BULGE_SUM_SERSIC": bsum,
        }
    ).to_parquet(d / "bulge.parquet")
    x = (np.log(wave) - np.log(wave[0])) / (np.log(wave[-1]) - np.log(wave[0]))
    mag = bulge_mag_blue + (bulge_mag_red - bulge_mag_blue) * x
    sed = np.full((4, len(wave)), np.nan, np.float32)
    sed[2] = 10 ** (-0.4 * (mag - 23.9))  # object "3" uses host 1
    np.save(d / "bulge_sed.npy", sed)
    info = {"version": 1, "wave_angstrom": [float(w) for w in wave]}
    (d / "BULGE.json").write_text(json.dumps(info))


def test_colour_gradients_keep_totals_and_make_red_bands_concentrated(hostimg, tmp_path):
    wave = np.geomspace(1000.0, 50000.0, 250)
    # no bulge files yet
    with pytest.raises(ValueError):
        hostimg.draw([2], "LSST", gradients=True)
    _write_hostsed(tmp_path, ["1", "2", "3"], [22.0, 22.5, 21.0], wave)
    # flat host spectrum at 21; bulge 23.5 mag in the far UV and 20 at 5 um: a red bulge with
    # about 36% of the g light and 65% of the y light (the plain picture has 50%)
    _add_bulge(tmp_path, wave, 23.5, 20.0)
    hi = HostImages(tmp_path)
    assert hi.has_gradients
    kw = {"pixels": 96, "centre": "host", "noise": False}
    plain = hi.draw([0, 2], "LSST", **kw)
    grad = hi.draw([0, 2], "LSST", gradients=True, **kw)
    # totals: the host's brightness in each band, with or without gradients
    np.testing.assert_allclose(
        grad["noiseless"].sum((-1, -2)).numpy(),
        plain["noiseless"].sum((-1, -2)).numpy(),
        rtol=1e-4,
    )
    # host 0 has no usable fit: same picture
    np.testing.assert_allclose(
        grad["noiseless"][0].numpy(), plain["noiseless"][0].numpy(), rtol=1e-5
    )
    bf = grad["bulge_fraction"].numpy()
    b = {x: i for i, x in enumerate(grad["bands"])}
    assert bf[0].max() == 0 and 0 < bf[1, b["u"]] < bf[1, b["g"]] < 0.5 < bf[1, b["y"]] < 1
    assert plain["bulge_fraction"].numpy().max() == 0

    def var(im):
        j = np.arange(im.shape[-1]) - (im.shape[-1] - 1) / 2
        return float((im.sum(0) * j**2).sum() / im.sum())

    g = grad["noiseless"][1].numpy()
    # g (mostly disk) spreads out and y (more bulge) tightens, compared with the plain picture
    p = plain["noiseless"][1].numpy()
    assert var(g[b["g"]]) > 1.05 * var(p[b["g"]]) and var(g[b["y"]]) < 0.99 * var(p[b["y"]])
    assert var(g[b["y"]]) / var(g[b["g"]]) < var(p[b["y"]]) / var(p[b["g"]]) - 0.02


# ---------------------------------------------------------------- per-visit images
def _visits(snids, bands, flux, psf_sig1=3.5, sky=40.0, zeropt=31.0, survey="LSST"):
    n = len(snids)
    return pd.DataFrame(
        {
            "SNID": snids,
            "MJD": 60000.0 + np.arange(n),
            "BAND": bands,
            "SURVEY": [survey] * n,
            "PHOTFLAG": [0] * n,
            "PSF_SIG1": [psf_sig1] * n,
            "SKY_SIG": [sky] * n,
            "ZEROPT": [zeropt] * n,
            "SIM_FLUXCAL_TRUE": flux,
        }
    )


def test_draw_visits_adds_the_transient_and_the_visit_noise(hostimg):
    from elynx_data.host_images import FLUXCAL_TO_NJY
    from elynx_data.surveycard import njy_per_electron

    card = SurveyCard.load("LSST")
    v = _visits(["3", "4", "3"], ["r", "r", "i"], [100.0, 10000.0, 0.0])
    kw = {"pixels": 64, "noise": False}
    o = hostimg.draw_visits(v, card, **kw)
    assert o["science"].shape == (3, 64, 64) and o["has_host"].tolist() == [True, False, True]
    # transient: a point source with the true flux; none in the last visit
    tot = o["transient"].sum((1, 2)).numpy()
    np.testing.assert_allclose(tot, np.array([100.0, 10000.0, 0.0]) * FLUXCAL_TO_NJY, rtol=1e-3)
    # science = host + transient; the host's total is its brightness (21 mag, SCALE 2)
    host = o["science_noiseless"].sum((1, 2)).numpy() - tot
    np.testing.assert_allclose(host, [10 ** (-0.4 * (21 - 31.4)), 0, 10 ** (-0.4 * (21 - 31.4))],
                               rtol=3e-3, atol=1e-3)  # fmt: skip
    # PSF from PSF_SIG1 (pixels) and the card's pixel size
    pix = card.band_value("r", "pixel_scale_arcsec")
    assert o["psf_fwhm"][0].item() == pytest.approx(3.5 * 2.3548 * pix, rel=1e-4)
    # no host, so the difference is the transient (the reference is empty)
    torch.testing.assert_close(o["difference_noiseless"][1], o["transient"][1])
    # noise: sky (SKY_SIG electrons) plus photon noise of the light
    g = torch.Generator().manual_seed(3)
    on = hostimg.draw_visits(v, card, pixels=64, generator=g)
    sky = 40.0 * float(njy_per_electron(31.0))
    assert o["sky_sigma"][0].item() == pytest.approx(sky, rel=1e-5)
    r = (on["science"] - on["science_noiseless"])[1, :10, :10]  # far from the source
    assert float(r.std()) == pytest.approx(sky, rel=0.15)
    peak = (on["science"] - on["science_noiseless"])[1, 30:34, 30:34]
    assert float(peak.std()) > 1.5 * sky  # the bright transient adds photon noise
    with pytest.raises(ValueError):
        hostimg.draw_visits(_visits(["3"], ["VIS"], [1.0]), card)
    with pytest.raises(ValueError):
        hostimg.draw_visits(v.drop(columns="ZEROPT"), card)


def _write_phot(tmp_path):
    """A PHOT file with objects 1-3: LSST and ZTF rows."""
    d = tmp_path / "X_A" / "parquet"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for sn in ("1", "2", "3"):
        for k in range(6):
            rows.append((sn, 60000.0 + k, "r", "LSST", 10.0 * k if sn != "3" else 5.0))
        rows.append((sn, 60010.0, "g", "ZTF", 1.0))
    p = pd.DataFrame(rows, columns=["SNID", "MJD", "BAND", "SURVEY", "SIM_FLUXCAL_TRUE"])
    p["PHOTFLAG"], p["PSF_SIG1"], p["SKY_SIG"], p["ZEROPT"] = 0, 3.0, 30.0, 31.0
    p.to_parquet(d / "X_A-0001_PHOT.parquet", index=False)


def test_read_visits_filters_and_keeps_the_brightest(hostimg, tmp_path):
    from elynx_data.host_images import read_visits

    _write_phot(tmp_path)
    v = read_visits(tmp_path, "LSST")
    assert len(v) == 18 and set(v.SURVEY) == {"LSST"} and set(v.CLASS) == {"A"}
    assert len(read_visits(tmp_path, "ZTF", snids=["2"])) == 1
    assert len(read_visits(tmp_path, "LSST", classes=["B"])) == 0
    k = read_visits(tmp_path, "LSST", max_per_object=2, seed=4)
    assert k.groupby("SNID").size().tolist() == [2, 2, 2]
    # the brightest visit (50 at MJD 60005) is always kept
    assert (k[k.SNID == "1"].SIM_FLUXCAL_TRUE == 50.0).any()
    assert k.equals(read_visits(tmp_path, "LSST", max_per_object=2, seed=4))


def test_loader_adds_visit_images(hostimg, tmp_path):
    from elynx_data.host_images import HostImageLoader

    _write_phot(tmp_path)
    ld = _FakeLoader([{"index": torch.tensor([0, 2, 3])}])
    loader = HostImageLoader(ld, {"D": hostimg}, pixels=32, seed=1, visits=4, visit_survey="LSST")
    b = next(iter(loader))
    assert b["visit_image"]["science"].shape == (3, 4, 32, 32)
    # objects 1 and 3 have LSST visits; object 4 has none
    assert b["visit_mask"].sum(1).tolist() == [4, 4, 0]
    assert (b["visit_band"][2] == -1).all() and (b["visit_mjd"][0] >= 60000).all()
    assert b["visit_image"]["science"][2].abs().sum() == 0
    w = b["visit_image"]
    torch.testing.assert_close(w["difference"], w["science"] - w["reference"])
