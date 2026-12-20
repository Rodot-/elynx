import warnings

import numpy as np
import pandas as pd
import pytest

import elynx  # noqa: F401  (cache env vars)

warnings.filterwarnings("ignore")


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def toy_obs_table():
    """A small location-free survey table with two filters and a 2-day cadence."""
    from elynx.surveys.base import MaglimObsTable

    class ToyObsTable(MaglimObsTable):
        _default_survey_values = {
            **MaglimObsTable._default_survey_values,
            "pixel_scale": 0.2,
            "read_noise": 5.0,
            "dark_current": 0.0,
            "radius": 1.0,
            "zp_per_sec": {"g": 28.5, "r": 28.3},
            "survey_name": "TOY",
        }

    t = np.arange(60000.0, 60400.0, 2.0)
    n = len(t)
    df = pd.DataFrame(
        {
            "time": np.repeat(t, 2) + np.tile([0.0, 0.02], n),
            "ra": 0.0,
            "dec": 0.0,
            "filter": np.tile(["g", "r"], n),
            "maglim": 24.0,
            "seeing": 1.0,
            "exptime": 30.0,
            "field_group": "all",
        }
    )
    return ToyObsTable(df)


@pytest.fixture(autouse=True)
def _no_real_run_registry(tmp_path_factory, monkeypatch):
    """Keep tests out of the user's run records and settings (``elynx runs``, ``settings``)."""
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path_factory.mktemp("elynx_state")))
    monkeypatch.setenv("ELYNX_SETTINGS_DIR", str(tmp_path_factory.mktemp("elynx_config")))
