"""Peculiar velocities (issue #31)."""

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from elynx.simulate import C_KMS, observed_redshift_distance, peculiar_velocities


def test_peculiar_velocities_off_and_reproducible():
    assert peculiar_velocities(None, 1, 5) is None
    assert peculiar_velocities({"sigma": 0}, 1, 5) is None
    a = peculiar_velocities({"sigma": 300}, 7, 20000)
    assert np.array_equal(a, peculiar_velocities({"sigma": 300}, 7, 20000))
    assert abs(a.std() - 300) < 10 and abs(a.mean()) < 10


def test_observed_redshift_and_distance():
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    z = np.array([0.01, 0.1, 1.0])
    z0, d0 = observed_redshift_distance(cosmo, z, None)
    assert z0 is z and np.allclose(d0, cosmo.luminosity_distance(z).to_value("pc"))
    v = np.array([300.0, -300.0, 300.0])
    zo, d = observed_redshift_distance(cosmo, z, v)
    assert np.allclose(zo, (1 + z) * (1 + v / C_KMS) - 1)
    # Davis et al. 2011: d_L scales with (1 + z_obs) / (1 + z_cos)
    assert np.allclose(d / d0, (1 + zo) / (1 + z))
    # at z = 0.01, 300 km/s moves the redshift by about 0.001
    assert abs(zo[0] - z[0] - 0.00101) < 2e-5


def test_host_psf_flux_disk():
    """An exponential disk's light inside a PSF: centre value, fall-off, never above the total."""
    from elynx.host_noise import host_psf_flux_njy

    total = 10 ** (-0.4 * (20.0 - 31.4))
    h = 1.0 / 1.678
    f0 = host_psf_flux_njy(20.0, 0.0, 1.0, np.array([0.5]))[0]
    assert np.isclose(f0, total / (2 * np.pi * h * h) * 0.5)
    f1 = host_psf_flux_njy(20.0, 1.0, 1.0, np.array([0.5]))[0]
    assert np.isclose(f1 / f0, np.exp(-1.678))
    assert host_psf_flux_njy(20.0, 0.0, 1.0, np.array([1e6]))[0] == total
    assert host_psf_flux_njy(np.nan, 0.0, 1.0, np.array([0.5]))[0] == 0.0


def test_host_band_mag_interpolates():
    """Magnitudes interpolate in log wavelength and skip missing bands."""
    from elynx.host_images import HOST_SED_BANDS
    from elynx.host_noise import host_band_mag

    waves = np.array(list(HOST_SED_BANDS.values()))
    sed = np.linspace(22.0, 20.0, len(waves))
    assert np.isclose(host_band_mag(sed, waves[2]), sed[2])
    mid = np.exp(0.5 * (np.log(waves[2]) + np.log(waves[3])))
    assert np.isclose(host_band_mag(sed, mid), 0.5 * (sed[2] + sed[3]))
    sed[3] = -99.0
    assert np.isfinite(host_band_mag(sed, waves[3]))
    assert np.isnan(host_band_mag(np.full(len(waves), np.nan), 5000.0))


def test_host_info_hostless():
    """Hostless objects get no host noise."""
    from elynx.host_noise import host_info

    assert host_info({"HOSTGAL_OBJID": -9, "HOSTGAL_DDLR": -9, "HOSTGAL_SNSEP": -9}, None) is None
