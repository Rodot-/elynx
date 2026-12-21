"""Missing-value rules: fillers per column, and that -9 / -1 stay real values elsewhere."""

import numpy as np

from elynx_data import missing


def test_fillers_per_column():
    assert missing.fillers("HOSTGAL_SPECZ") == (-9.0,)
    assert missing.fillers("HOSTGAL_MAG_u") == (-999.0,)
    assert missing.fillers("HOSTGAL_DEC") == (-999.0,)
    assert -9.0 in missing.fillers("HOSTGAL_PHOTOZ")
    assert missing.fillers("SPEC_Z") == (-9.0,) and missing.fillers("SIM_SPEC_PHASE") == (-9.0,)
    assert missing.fillers("SIM_LOGXLAN") == () and missing.fillers("SIM_LOGMASS") == ()


def test_is_missing():
    m = missing.is_missing("HOSTGAL_SPECZ", np.array([0.1, -9.0, np.nan, -999.0]))
    assert m.tolist() == [False, True, True, False]
    assert missing.is_missing("HOSTGAL_DEC", np.array([-9.0, -999.0])).tolist() == [False, True]
    assert missing.is_missing("SIM_LOGMASS", np.array([-1.0, np.nan])).tolist() == [False, True]
    t = missing.is_missing("MODEL", np.array(["SNIa", "", None, "nan"], dtype=object))
    assert t.tolist() == [False, True, True, True]


def test_add_rule():
    before = list(missing.RULES)
    try:
        missing.add_rule("MY_*", [-1])
        assert missing.is_missing("MY_COL", np.array([-1.0, 0.0])).tolist() == [True, False]
    finally:
        missing.RULES[:] = before
