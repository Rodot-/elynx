"""Explorer views: computed columns, missing values, regions and filter states (#154)."""

import numpy as np
import pytest
from elynx_interactive.server import create_app
from elynx_interactive.viewdata import View, describe
from fastapi.testclient import TestClient


class Fake:
    """A dataset with four objects and a host column that uses -999 for 'no host'."""

    cols = {
        "SNID": np.array(["1", "2", "3", "4"], dtype=object),
        "MODEL": np.array(["Ia", "Ia", "TDE", "TDE"], dtype=object),
        "RA": np.array([10.0, 20.0, 30.0, 40.0]),
        "DEC": np.array([0.0, 5.0, -5.0, 10.0]),
        "MAG_g": np.array([20.0, 21.0, 22.0, np.nan]),
        "MAG_r": np.array([19.5, 21.5, 21.0, 20.0]),
        "HOSTGAL_LOGMASS": np.array([10.0, -999.0, 9.0, 11.0]),
    }

    def columns(self):
        return [{"name": k, "type": "text" if v.dtype == object else "number"}
                for k, v in self.cols.items()]  # fmt: skip

    def column(self, name):
        return self.cols[name]


def test_computed_columns():
    v = View(Fake(), {"computed": [
        {"name": "gr", "op": "-", "a": "MAG_g", "b": "MAG_r"},
        {"name": "red", "op": ">", "a": "gr", "b": 0},
        {"name": "pick", "op": "where", "a": "red", "b": "MAG_g", "c": -1},
        {"name": "lm", "op": "pow10", "a": "HOSTGAL_LOGMASS"},
        {"name": "isia", "op": "==", "a": "MODEL", "b": "Ia"},
    ]})  # fmt: skip
    assert np.allclose(v.column("gr")[:3], [0.5, -0.5, 1.0]) and np.isnan(v.column("gr")[3])
    assert v.column("red")[:3].tolist() == [1, 0, 1] and np.isnan(v.column("red")[3])
    assert v.column("pick")[:3].tolist() == [20.0, -1.0, 22.0]
    assert np.isnan(v.column("lm")[1])  # the -999 filler is missing, not 10^-999
    assert v.column("isia").tolist() == [1, 1, 0, 0]
    assert describe({"name": "gr", "op": "-", "a": "MAG_g", "b": "MAG_r"}) == "MAG_g - MAG_r"
    for bad in (
        {"name": "MAG_g", "op": "abs", "a": "MAG_r"},  # already a column
        {"name": "x y", "op": "abs", "a": "MAG_r"},
        {"name": "x", "op": "eval", "a": "MAG_r"},
        {"name": "x", "op": "+", "a": "nope", "b": 1},
        {"name": "x", "op": "+", "a": "MAG_g"},  # b missing
    ):
        with pytest.raises(ValueError):
            View(Fake(), {"computed": [bad]})


def test_filters_missing_region_and_states():
    f = Fake()
    miss = {"kind": "missing", "column": "HOSTGAL_LOGMASS"}
    assert View(f, {"filters": [miss]}).mask().tolist() == [True, False, True, True]
    assert View(f, {"filters": [{**miss, "state": "off"}]}).mask().all()
    faded = View(f, {"filters": [{**miss, "state": "faded"}]})
    assert faded.mask("on").all() and faded.mask("faded").tolist() == [True, False, True, True]
    box = {
        "kind": "region",
        "shape": "box",
        "x": "MAG_r",
        "y": "RA",
        "points": [[19, 0], [21.2, 35]],
    }
    assert View(f, {"filters": [box]}).mask().tolist() == [True, False, True, False]
    tri = {"kind": "region", "shape": "lasso", "x": "RA", "y": "DEC",
           "points": [[5, -1], [25, -1], [25, 8], [5, 8]]}  # fmt: skip
    assert View(f, {"filters": [tri]}).mask().tolist() == [True, True, False, False]
    rng = {"column": "MAG_g", "min": 20.5}
    assert View(f, {"filters": [rng]}).mask().tolist() == [False, True, True, False]
    with pytest.raises(ValueError):
        View(f, {"filters": [{**rng, "state": "maybe"}]})


def test_points_and_ids_api(tiny):
    c = TestClient(create_app([tiny], "t"), headers={"x-elynx-token": "t"})
    cols = c.get("/api/datasets/0/columns").json()
    assert next(x for x in cols if x["name"] == "HOSTGAL_LOGMASS")["missing"] == [-999.0]
    view = {"x": "REDSHIFT_FINAL", "y": "zz", "color": "zz",
            "computed": [{"name": "zz", "op": "*", "a": "REDSHIFT_FINAL", "b": 2}],
            "filters": [{"column": "zz", "max": 1.0},
                        {"column": "MODEL", "values": ["TDE"], "state": "faded"}]}  # fmt: skip
    p = c.post("/api/datasets/0/points", json=view).json()
    assert all(abs(y - 2 * x) < 1e-9 for x, y in zip(p["x"], p["y"], strict=True))
    assert set(p["model"]) == {"TDE"} and p["faded"]["n_total"] > 0
    assert all(y <= 1.0 for y in p["y"] + p["faded"]["y"])
    ids = c.post("/api/datasets/0/ids", json=view).json()
    assert ids["n"] == p["n_total"] and sorted(ids["snids"]) == sorted(p["snid"])
    assert (
        c.post(
            "/api/datasets/0/points", json={**view, "computed": [{"name": "zz", "op": "eval"}]}
        ).status_code
        == 400
    )
    ops = c.get("/api/explorer/operators").json()
    assert {"op": "where", "text": "if a then b else c", "args": 3} in ops
    described = c.post("/api/explorer/computed", json={"dataset": 0, **view}).json()
    assert described[0]["computed"] == "REDSHIFT_FINAL × 2"
    assert c.get("/api/settings/ui").json() == {
        "auto_filter_missing": True,
        "max_faded_points": 50000,
    }
    r = c.put("/api/settings/ui", json={"auto_filter_missing": False, "max_faded_points": 3})
    assert r.json() == {"auto_filter_missing": False, "max_faded_points": 3}
    assert c.put("/api/settings/ui", json={"max_faded_points": -1}).status_code == 400
    p = c.post("/api/datasets/0/points", json=view).json()  # the cap now applies
    assert len(p["faded"]["x"]) == 3 < p["faded"]["n_total"]


def test_copy_as_code_matches_the_dashboard(tiny, capsys):
    """The script made by Copy as code finds the same objects as the dashboard, for every kind."""
    import matplotlib

    matplotlib.use("Agg")
    c = TestClient(create_app([tiny], "t"), headers={"x-elynx-token": "t"})
    p0 = c.post("/api/datasets/0/points", json={"x": "SKY"}).json()
    xs = sorted(p0["x"])
    view = {
        "x": "SKY", "color": "zz",
        "computed": [{"name": "zz", "op": "*", "a": "REDSHIFT_FINAL", "b": 2},
                     {"name": "tde", "op": "==", "a": "MODEL", "b": "TDE"}],
        "filters": [
            {"column": "zz", "max": 1.5},
            {"kind": "missing", "column": "HOSTGAL_LOGMASS"},
            {"column": "tde", "min": 0.5, "state": "off"},
            {"kind": "region", "shape": "box", "x": "SKY", "y": None,
             "points": [[xs[5], -1.0], [xs[-5], 1.0]], "id": "abcd1234"},
            {"kind": "region", "shape": "lasso", "x": "REDSHIFT_FINAL", "y": "NOBS_LSST",
             "points": [[0, 0], [0.8, 0], [0.8, 300], [0, 300]], "state": "faded"},
        ],
    }  # fmt: skip
    n = c.post("/api/datasets/0/points", json=view).json()["n_total"]
    assert 0 < n < p0["n_total"]
    code = c.post("/api/datasets/0/code", json=view).text
    import matplotlib.pyplot as plt

    plt.show = lambda: None
    exec(compile(code, "view.py", "exec"), {"__name__": "__main__"})  # noqa: S102
    printed = capsys.readouterr().out
    assert f"{n} objects" in printed, printed
