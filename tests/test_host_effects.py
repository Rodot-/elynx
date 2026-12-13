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
