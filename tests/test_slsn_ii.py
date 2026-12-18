"""SLSN-II classes and the SNIIn brightness cap (issue #121)."""

import numpy as np
import yaml

from elynx.config import load_class_config
from elynx.models.factory import build_model


def _peaks(cfg, n=4000, seed=1):
    spec = build_model(cfg)
    out = spec.sample(n, np.full(n, 0.1), np.random.default_rng(seed), np.full(n, 38.0))
    return out["peak_absmag_B"], out["selected_template"]


def test_sniin_classes_stop_at_minus_20():
    for name in ["SNIIn-Nugent", "SNIIn-MOSFIT"]:
        cfg = load_class_config(name)
        assert cfg["model"]["peak_absmag_max"] == -20.0
        peaks, _ = _peaks(cfg)
        assert peaks.min() >= -20.0


def test_cap_only_redraws_the_bright_objects():
    cfg = load_class_config("SNIIn-Nugent")
    free = {**cfg, "model": {k: v for k, v in cfg["model"].items() if k != "peak_absmag_max"}}
    capped, _ = _peaks(cfg)
    uncapped, _ = _peaks(free)
    keep = uncapped >= -20.0
    assert 0.02 < (~keep).mean() < 0.15  # the bright tail SLSN-II takes over
    # objects that were already fainter than the cap are left as they were
    assert np.array_equal(capped[keep], uncapped[keep])


def test_slsn_ii_classes_share_one_class_id_and_rate():
    csm, mag = load_class_config("SLSN-II-CSM"), load_class_config("SLSN-II-Magnetar")
    assert csm["classid"] == mag["classid"] == 2247
    assert {csm["gentype"], mag["gentype"]} == {141, 142}
    total = csm["rate"]["r0"] + mag["rate"]["r0"]
    assert abs(total - 1.04e-7) < 0.01e-7  # Quimby et al. 2013 at z = 0 (md14 shape)
    assert abs(csm["rate"]["r0"] / total - 0.8) < 0.01
    for cfg in (csm, mag):
        assert cfg["model"]["peak_absmag_range"][1] == -20.0  # meets the SNIIn cap


def test_broad_map_keeps_slsn_together():
    from importlib.resources import files

    broad = yaml.safe_load((files("elynx_data") / "maps" / "broad.yaml").read_text())
    assert broad["classes"]["SLSN"] == [2242, 2247]
