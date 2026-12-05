"""Optional PHOT columns (EXPTIME) are written only when the rows have them, in FITS and Parquet."""

import numpy as np
import pandas as pd
import pytest

from elynx.io import read_chunk, write_frames


def _phot(exptime):
    d = {
        "SNID": ["1", "1", "2"],
        "MJD": [1.0, 2.0, 3.0],
        "BAND": "g",
        "SURVEY": "LSST",
        "PHOTFLAG": 0,
        "FLUXCAL": 1.0,
        "FLUXCALERR": 0.1,
        "SIM_FLUXCAL_TRUE": 1.0,
        "SIM_MAGOBS": 27.5,
        "PSF_SIG1": 1.0,
        "SKY_SIG": 1.0,
        "ZEROPT": 30.0,
        "MJD_NATIVE": [1.0, 2.0, 3.0],
    }
    if exptime:
        d["EXPTIME"] = np.float32([30.0, 15.0, 30.0])
    return pd.DataFrame(d)


@pytest.mark.parametrize("fmt", ["fits", "parquet"])
@pytest.mark.parametrize("exptime", [True, False])
def test_exptime_round_trip(tmp_path, fmt, exptime):
    head = pd.DataFrame({"SNID": ["1", "2"], "RA": 0.0, "DEC": 0.0, "NOBS": [2, 1]})
    write_frames(head, _phot(exptime), None, tmp_path, "X-0001", fmt)
    phot = read_chunk(tmp_path, "X-0001")["phot"]
    assert len(phot) == 3
    if exptime:
        assert phot["EXPTIME"].tolist() == [30.0, 15.0, 30.0]
    else:
        assert "EXPTIME" not in phot
