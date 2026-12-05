"""Tests that need the downloaded inputs (run with ``pytest -m slow``)."""

import numpy as np
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def surveys():
    from elynx.surveys import build_survey

    return {name: build_survey(name) for name in ("rubin", "ztf", "ps1", "roman")}


def test_survey_depths_reasonable(surveys):
    from elynx.zmax import survey_depths

    expected = {
        "LSST": ("r", 23.8, 25.3),
        "ZTF": ("r", 20.0, 21.5),
        "PS1": ("r", 21.3, 22.6),
        "ROMAN": ("F129", 25.5, 27.5),
    }
    for s in surveys.values():
        band, lo, hi = expected[s.name]
        d = survey_depths(s, quantile=0.5)[band]
        assert lo < d < hi, (s.name, d)


def test_footprints(surveys):
    ra, dec = np.array([150.0, 30.0]), np.array([0.0, -60.0])
    assert surveys["rubin"].coverage_counts(ra, dec)[1] > 100  # Rubin WFD in the south
    assert surveys["ztf"].coverage_counts(ra, dec)[1] == 0  # ZTF cannot see dec -60
    assert surveys["roman"].location_free


def test_all_class_models_build_and_sample():
    from elynx.config import available_classes, load_class_config
    from elynx.models.factory import build_model

    rng = np.random.default_rng(0)
    for c in available_classes():
        spec = build_model(load_class_config(c))
        p = spec.sample(5, np.full(5, 0.1), rng, np.full(5, 38.3))
        assert all(len(np.atleast_1d(v)) == 5 for v in p.values()), c
