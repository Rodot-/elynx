"""Detection efficiency against S/N (issue #38)."""

import gzip

import numpy as np
import pytest

from elynx.detection import DetectionEfficiency, detection_rng, read_searcheff

FILE = """DOCUMENTATION:
  PURPOSE: test
DOCUMENTATION_END:
PHOTFLAG_DETECT: 4096
FILTER: g
ABS(SNR): 3.0 0.0
ABS(SNR): 5.0 0.5
ABS(SNR): 7.0 1.0
FILTER: rz   # two bands share a curve
SNR: 4.0 0.0
SNR: 6.0 1.0
"""


def test_read_and_probability(tmp_path):
    f = tmp_path / "eff.DAT.gz"
    with gzip.open(f, "wt") as fh:
        fh.write(FILE)
    curves = read_searcheff(f)
    assert sorted(curves) == ["g", "r", "z"]
    eff = DetectionEfficiency.from_cfg({"efficiency": str(f), "band_map": {"y": "z"}}, tmp_path)
    bands = np.array(["g", "g", "g", "g", "y", "r", "g"])
    snr = np.array([2.0, 4.0, 5.0, 20.0, 5.0, -8.0, np.nan])
    p = eff.probability(bands, snr)
    assert np.allclose(p, [0.0, 0.25, 0.5, 1.0, 0.5, 0.0, 0.0])  # negative S/N never detects
    with pytest.raises(KeyError, match="band_map"):
        eff.probability(np.array(["u"]), np.array([5.0]))


def test_no_section_keeps_the_hard_cut(tmp_path):
    assert DetectionEfficiency.from_cfg(None, tmp_path) is None
    assert DetectionEfficiency.from_cfg({}, tmp_path) is None
    with pytest.raises(FileNotFoundError):
        DetectionEfficiency.from_cfg({"efficiency": "missing.DAT"}, tmp_path)


def test_detection_rng_is_reproducible_and_independent():
    a = detection_rng(1, "SNIa", 7, "LSST").random(5)
    assert np.array_equal(a, detection_rng(1, "SNIa", 7, "LSST").random(5))
    assert not np.array_equal(a, detection_rng(1, "SNIa", 8, "LSST").random(5))
