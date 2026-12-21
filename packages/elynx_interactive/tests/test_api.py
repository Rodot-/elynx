"""The dashboard's HTTP API on a tiny dataset (no browser)."""

import ast

import numpy as np
import pytest
from elynx_interactive import data, registry
from elynx_interactive.server import create_app
from fastapi.testclient import TestClient

H = {"x-elynx-token": "secret"}


@pytest.fixture
def client(tiny):
    return TestClient(create_app([tiny], token="secret"))


def test_token_needed(client):
    assert client.get("/api/info").status_code == 401
    assert client.get("/api/info", headers={"x-elynx-token": "wrong"}).status_code == 401
    r = client.get("/api/info?token=secret")
    assert r.status_code == 200 and r.json()["read_only"] is True
    assert client.get("/api/datasets").status_code == 200  # the cookie set above
    assert client.get("/static/app.js").status_code == 200  # static files need no token


def test_pages_registry(client):
    names = [p["name"] for p in client.get("/api/info", headers=H).json()["pages"]]
    assert names[:2] == ["datasets", "explorer"]


def test_summary_and_parts(client, tiny):
    s = client.get("/api/datasets/0/summary", headers=H).json()
    assert s["objects"] == 160 and s["models"] == {"KN_K17": 10, "SNIa-SALT3": 120, "TDE": 30}
    assert s["surveys"] == ["LSST", "ZTF"] and s["made_up_surveys"] == []
    assert s["parts"]["spectra"]["present"] and not s["parts"]["host_images"]["present"]
    assert s["parts"]["made_up_surveys"]["present"]
    assert s["parts"]["host_images"]["add"] == f"elynx add-host-images -d {tiny}"
    assert s["rebuild"].startswith("elynx rebuild")


def test_columns_generic(client):
    cols = {c["name"]: c for c in client.get("/api/datasets/0/columns", headers=H).json()}
    assert cols["REDSHIFT_FINAL"]["type"] == "number" and cols["SIM_TYPE_NAME"]["type"] == "text"
    assert "SIM_TDE_ONLY" in cols  # a column only one model has is still offered
    assert cols["GROUP"]["type"] == "text"


def test_points_sky_and_filters(client):
    p = client.post(
        "/api/datasets/0/points", headers=H, json={"x": "SKY", "color": "MODEL"}
    ).json()
    assert p["n_total"] == p["n_shown"] == 160 and p["graticule"]
    assert max(abs(x) for x in p["x"]) <= 2 * np.sqrt(2) + 1e-9
    assert p["categories"][0] == "SNIa-SALT3"  # by count, fixed for the whole dataset
    body = {
        "x": "REDSHIFT_FINAL",
        "y": "SIM_TDE_ONLY",
        "color": "MODEL",
        "filters": [
            {"column": "MODEL", "values": ["TDE", "KN_K17"]},
            {"column": "REDSHIFT_FINAL", "max": 0.5},
        ],
    }
    p = client.post("/api/datasets/0/points", headers=H, json=body).json()
    assert set(p["model"]) <= {"TDE"}  # KN_K17 has no SIM_TDE_ONLY: NaN points are left out
    assert all(x <= 0.5 for x in p["x"])
    # the category order (so the colours) does not change with the filter
    assert p["categories"][0] == "SNIa-SALT3"


def test_points_sampled_keep_class_shares(client):
    body = {"x": "REDSHIFT_FINAL", "y": "HOSTGAL_LOGMASS", "max_points": 40}
    p = client.post("/api/datasets/0/points", headers=H, json=body).json()
    assert p["n_total"] == 160 and 35 <= p["n_shown"] <= 45 and p["density"] is not None
    assert "KN_K17" in p["model"]  # small classes keep at least one point
    assert p["model"].count("SNIa-SALT3") == 30


def test_bad_column(client):
    r = client.post("/api/datasets/0/points", headers=H, json={"x": "NOPE", "y": "RA"})
    assert r.status_code == 400


def test_object(client):
    o = client.get("/api/datasets/0/objects/1", headers=H).json()
    assert o["model"] == "SNIa-SALT3"
    types = [p["type"] for p in o["products"]]
    assert types == ["light_curves", "spectra", "host_spectrum"]
    assert o["made_up_surveys"] == ["MUA001"] and "MUA001" in o["light_curves"]
    assert o["bands"]["LSST"]["g"] == pytest.approx(4787, abs=50)  # pivot from the survey card
    lc = o["light_curves"]["LSST"]["g"]
    assert len(lc["mjd"]) == 30 and any(lc["detected"])
    t = o["truth"]["LSST"]["r"]
    assert t["mjd"][1] - t["mjd"][0] == 0.5 and max(t["flux"]) == pytest.approx(1000)
    sp = o["spectra"][0]
    assert sp["wave"][0] == 4050 and len(sp["flux"]) == 40
    assert len(o["host_spectrum"]["wave"]) == 50
    o2 = client.get("/api/datasets/0/objects/150", headers=H).json()
    assert o2["model"] == "TDE" and o2["spectra"] == []
    assert client.get("/api/datasets/0/objects/9999", headers=H).status_code == 404


def test_object_without_host_images(client):
    r = client.get("/api/datasets/0/objects/1/host_images?survey=LSST", headers=H)
    assert r.status_code == 404


def test_open_and_browse(client, tiny, monkeypatch):
    monkeypatch.setenv("ELYNX_OUTPUT_DIR", str(tiny.parent))
    b = client.get("/api/browse", headers=H).json()
    assert b["path"] == str(tiny.parent)
    assert b["folders"][0] == {
        "name": tiny.name,
        "path": str(tiny),
        "is_dataset": True,
        "is_benchmark": False,
    }
    assert client.get("/api/browse?path=/no/such/dir", headers=H).status_code == 404
    r = client.post("/api/datasets", headers=H, json={"path": str(tiny)}).json()
    assert r["id"] == 0  # already open
    assert (
        client.post("/api/datasets", headers=H, json={"path": str(tiny.parent)}).status_code == 400
    )


def test_start_without_dataset(tiny):
    c = TestClient(create_app([], token="secret"))
    assert c.get("/api/datasets", headers=H).json() == []
    assert c.post("/api/datasets", headers=H, json={"path": str(tiny)}).json()["id"] == 0


def test_copy_as_code_is_valid_python(client):
    view = {
        "x": "SKY",
        "color": "GROUP",
        "filters": [{"column": "MODEL", "values": ["TDE"]}, {"column": "RA", "min": 10}],
    }
    code = client.post("/api/datasets/0/code", headers=H, json=view).text
    ast.parse(code)
    assert "Catalog.open(" in code and "BenchClassMap" in code and ">= 10.0" in code


def test_export_commands(client, tiny):
    cmds = client.post("/api/datasets/0/export_commands", headers=H, json={}).json()
    assert cmds[0]["command"] == f"elynx subset {tiny} SELECTION --ids selection_ids.txt"
    assert {c["name"] for c in cmds} == {e["name"] for e in registry.exporters()}


def test_mollweide_edges():
    x, y = data.mollweide(np.array([180.0, 0.001, 90.0]), np.array([0.0, 0.0, 90.0]))
    assert abs(x[0]) < 1e-9 and abs(x[1] - 2 * np.sqrt(2)) < 1e-3  # RA 0 at the left edge
    assert abs(y[2] - np.sqrt(2)) < 1e-6
