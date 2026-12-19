"""Run option ``sed_extension``: red tail past a model's wavelength range (issue #32)."""

import numpy as np
import pytest

from elynx.config import load_class_config, load_config
from elynx.models.factory import LABEL, build_model
from elynx.models.sed_extension import (
    RedPowerLawTail,
    apply_sed_extension,
    extended_share,
    sed_extension_settings,
)
from elynx.pipeline import _pilot_key, compat_value, fingerprint, zmax_cache_key


def test_settings():
    assert sed_extension_settings({}) is None
    assert sed_extension_settings({"sed_extension": None}) is None
    assert sed_extension_settings({"sed_extension": False}) is None
    assert sed_extension_settings({"sed_extension": True}) == {
        "index": 2.0,
        "max_wavelength": None,
    }
    assert sed_extension_settings({"sed_extension": {"index": 3, "max_wavelength": 5e4}}) == {
        "index": 3.0,
        "max_wavelength": 5e4,
    }
    # a stored fingerprint reads back the same
    stored = sed_extension_settings({"sed_extension": True})
    assert sed_extension_settings({"sed_extension": stored}) == stored
    with pytest.raises(ValueError):
        sed_extension_settings({"sed_extension": {"slope": 2}})
    with pytest.raises(ValueError):
        sed_extension_settings({"sed_extension": {"index": -1}})


def test_tail_shape():
    tail = RedPowerLawTail(index=2.0)
    last_w = np.arange(9900.0, 10001.0, 10.0)
    last_f = np.array([np.full(11, 4.0), np.full(11, -1.0)])  # second row: negative -> 0
    out = tail.extrapolate_wavelength(last_w, last_f, np.array([10000.0, 20000.0]))
    assert out.shape == (2, 2)
    assert np.allclose(out[0], [4.0, 1.0])  # (2)^-2
    assert np.all(out[1] == 0.0)


def test_off_keeps_keys_and_model():
    cfg = load_config(None, {})
    assert compat_value(cfg, "sed_extension") is None
    assert "sed_extension" in fingerprint(cfg)
    on = load_config(None, {"sed_extension": True})
    ccfg = load_class_config("SNIa-SALT3")
    # runs without the option keep their cache keys (z_max and pilot)
    assert _pilot_key("SNIa-SALT3", ccfg, cfg) != _pilot_key("SNIa-SALT3", ccfg, on)
    assert zmax_cache_key(cfg) != zmax_cache_key(on)
    spec = build_model(ccfg)
    apply_sed_extension(spec, cfg)
    assert spec.sed_extension is None and spec.model_wave_range is None


def _state(spec, z=0.05, n=2):
    rng = np.random.default_rng(1)
    par = spec.sample(n, np.full(n, z), rng, np.full(n, 36.7))
    given = {"ra": np.zeros(n), "dec": np.zeros(n), "redshift": np.full(n, z), "t0": np.zeros(n)}
    given["distance"] = np.full(n, 2.2e8)
    for k, v in par.items():
        if k in spec.model.setters:
            given[k] = np.asarray(v)
    states = spec.model.sample_parameters(given_args={LABEL: given}, num_samples=n, rng_info=rng)
    return next(iter(states)), {k: v[0] for k, v in par.items()}


def test_tail_on_salt3():
    ccfg = load_class_config("SNIa-SALT3")
    base = build_model(ccfg)
    ext = build_model(ccfg)
    apply_sed_extension(ext, load_config(None, {"sed_extension": True}))
    state, p = _state(base)
    lo, hi = base.wave_range(p)
    assert ext.model_wave_range(p) == (lo, hi)
    assert ext.wave_range(p) == (lo, np.inf)
    t = np.array([0.0, 10.0])
    w_in = np.linspace(lo + 50, hi - 50, 40)
    w_out = np.array([hi * 1.5, hi * 3.0])
    w = np.concatenate([w_in, w_out])
    f0 = base.model.evaluate_sed(t, w, graph_state=state)
    f1 = ext.model.evaluate_sed(t, w, graph_state=state)
    assert np.allclose(f0[:, : len(w_in)], f1[:, : len(w_in)])  # inside: unchanged
    assert np.all(f0[:, len(w_in) :] == 0.0)  # without: zero past the edge
    tail = f1[:, len(w_in) :]
    assert np.all(tail > 0.0)
    assert np.allclose(tail[:, 1] / tail[:, 0], (3.0 / 1.5) ** -2)  # Rayleigh-Jeans


class _Band:
    def __init__(self, lo, hi):
        self.waves = np.linspace(lo, hi, 101)
        self.normalized_system_response = np.column_stack([self.waves, np.ones(101)])


def test_extended_share():
    band = _Band(10000.0, 20000.0)
    assert extended_share(band, 0.0, 25000.0) == 0.0
    assert extended_share(band, 0.0, 5000.0) == 1.0
    assert extended_share(band, 0.0, 15000.0) == pytest.approx(0.5, abs=0.02)
    assert extended_share(band, 1.0, 7500.0) == pytest.approx(0.5, abs=0.02)  # rest 5000-10000
