"""Benchmark pages: reading results.json generically, aggregating, LaTeX and code exports."""

import json
from pathlib import Path

import pytest
from elynx_interactive import bench
from elynx_interactive.server import create_app
from fastapi.testclient import TestClient


@pytest.fixture
def client(tiny, bench_dir):
    app = create_app([tiny], token="t", benchmarks=[bench_dir])
    return TestClient(app, headers={"x-elynx-token": "t"})


def test_token_needed(bench_dir):
    c = TestClient(create_app(benchmarks=[bench_dir], token="t"))
    assert c.get("/api/benchmarks").status_code == 401


def test_page_and_views_registered(client):
    info = client.get("/api/info").json()
    page = next(p for p in info["pages"] if p["name"] == "benchmarks")
    assert page["needs_dataset"] is False
    assert {v["name"] for v in info["bench_views"]} >= {"gap_closed", "survey_matrix"}


def test_summary(client):
    s = client.get("/api/benchmarks/0/summary").json()
    assert [t["name"] for t in s["tests"]] == ["T3", "T8"]
    t3 = s["tests"][0]
    assert t3["title"] == "T3: classification from features"
    assert t3["tables"] == {"runs": 36, "gap_closed": 8}  # class_rates is not a table
    assert t3["datasets"] == {"train": "TINY_DS"} and t3["figures"] == 1


def test_test_detail_is_generic(client):
    t = client.get("/api/benchmarks/0/tests/T3").json()
    runs = t["tables"]["runs"]
    assert [lab["name"] for lab in runs["labels"]] == ["window", "model", "run"]
    assert runs["metrics"] == ["balanced_accuracy", "macro_f1"]  # seed is not a metric
    assert t["other"] == {"class_rates": {"fine": {"TDE": 3.0}}}
    assert t["figures"] == ["cm.png"]  # only figure and report file types
    assert [v["name"] for v in t["views"]] == [
        "gap_closed", "class_heatmap", "precision_recall", "by_window", "seed_spread", "confusion",
        "roc",
    ]  # fmt: skip
    assert client.get("/api/benchmarks/0/tests/T8").json()["views"][0]["name"] == "survey_matrix"


def test_report_has_no_raw_html(client):
    html = client.get("/api/benchmarks/0/tests/T3").json()["report_html"]
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "<table>" in html and 'src="figures/cm.png"' in html


def test_aggregate_averages_seeds(client):
    view = {
        "metric": "balanced_accuracy",
        "group": "model",
        "color": "run",
        "fixed": {"window": "all"},
    }
    cells = client.post("/api/benchmarks/0/tests/T3/tables/runs/aggregate", json=view).json()
    assert len(cells) == 6 and all(c["n"] == 3 for c in cells)
    rf = next(c for c in cells if c["group"] == "rf" and c["color"] == "transfer")
    assert rf["mean"] == pytest.approx(0.21) and rf["min"] == pytest.approx(0.2)
    assert rf["max"] == pytest.approx(0.22)
    # "*" averages over a label on purpose
    view["fixed"] = {"window": "*"}
    cells = client.post("/api/benchmarks/0/tests/T3/tables/runs/aggregate", json=view).json()
    assert all(c["n"] == 6 for c in cells)


def test_aggregate_errors(client):
    url = "/api/benchmarks/0/tests/T3/tables/nope/aggregate"
    assert client.post(url, json={"metric": "x"}).status_code == 404
    url = "/api/benchmarks/0/tests/T3/tables/runs/aggregate"
    assert client.post(url, json={}).status_code == 400
    assert client.get("/api/benchmarks/0/tests/T99").status_code == 404
    assert client.get("/api/benchmarks/5/summary").status_code == 404


def test_latex(client):
    view = {
        "metric": "balanced_accuracy",
        "group": "model",
        "color": "run",
        "fixed": {"window": "all"},
    }
    tex = client.post("/api/benchmarks/0/tests/T3/tables/runs/latex", json=view).text
    assert r"\begin{tabular}{lccc}" in tex and r"\toprule" in tex
    assert r"model & transfer & elynx & upper \\" in tex
    assert "rf & 0.210 [0.200, 0.220]" in tex
    assert "balanced\\_accuracy" in tex  # underscores escaped


def test_copy_as_code_runs(client, capsys):
    view = {
        "metric": "balanced_accuracy",
        "group": "model",
        "color": "run",
        "fixed": {"window": "all"},
    }
    code = client.post("/api/benchmarks/0/tests/T3/tables/runs/code", json=view).text
    compile(code, "view.py", "exec")
    exec(code, {})
    out = capsys.readouterr().out
    assert "0.21" in out and "lgbm" in out


def test_files_stay_inside_the_test(client):
    r = client.get("/api/benchmarks/0/tests/T3/files/figures/cm.png")
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG")
    for bad in ("figures/notes.txt", "../T8/results.json", "..%2FT8%2Fresults.json", "nope.png"):
        assert client.get(f"/api/benchmarks/0/tests/T3/files/{bad}").status_code == 404


def test_open_and_browse(tiny, bench_dir, monkeypatch):
    c = TestClient(create_app(token="t"), headers={"x-elynx-token": "t"})
    assert c.get("/api/benchmarks").json() == []
    assert c.post("/api/benchmarks", json={"path": str(tiny)}).status_code == 400
    r = c.post("/api/benchmarks", json={"path": str(bench_dir)}).json()
    assert r == {"id": 0, "name": "tiny_bench"}
    assert c.post("/api/benchmarks", json={"path": str(bench_dir)}).json()["id"] == 0
    # one test's folder opens too
    one = c.post("/api/benchmarks", json={"path": str(bench_dir / "T8")}).json()
    assert [t["name"] for t in c.get(f"/api/benchmarks/{one['id']}/summary").json()["tests"]] == [
        "T8"
    ]
    monkeypatch.setenv("ELYNX_OUTPUT_DIR", str(bench_dir.parent))
    b = c.get("/api/browse").json()
    f = next(x for x in b["folders"] if x["name"] == "tiny_bench")
    assert f["is_benchmark"] and not f["is_dataset"]
    assert c.get("/api/browse", params={"path": str(bench_dir)}).json()["is_benchmark"]


def test_natural_test_order(tmp_path):
    for n in ("T10", "T2", "T1", "T5nn", "T5"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "results.json").write_text(json.dumps({"provenance": {}, "results": {}}))
    assert bench.BenchFolder(tmp_path).tests() == ["T1", "T2", "T5", "T5nn", "T10"]


def test_tex_escapes():
    assert bench._tex("a_b & 50% #1 {x} ~ ^ \\") == (
        r"a\_b \& 50\% \#1 \{x\} \textasciitilde{} \textasciicircum{} \textbackslash{}"
    )


def test_views_of_148_registered_and_their_tables_exist(tmp_path):
    """#148 part 1: each custom view is registered for tests whose table it reads."""
    from conftest import write_view_bench
    from elynx_interactive import registry
    from elynx_interactive.bench import BenchFolder

    folder = BenchFolder(write_view_bench(tmp_path))
    want = {
        "class_heatmap": ("T3", "per_class"), "precision_recall": ("T3", "per_class"),
        "by_window": ("T3", "runs"), "forecast": ("T7", "runs"), "coverage": ("T5nn", "runs"),
        "forest": ("T1", "by_class"), "leakage": ("T2", "by_class"), "seed_spread": ("T3", "runs"),
    }  # fmt: skip
    views = {v["name"]: v for v in registry.bench_views()}
    for name, (test, table) in want.items():
        v = views[name]
        assert test in v["tests"] and v["table"] == table
        assert table in folder.test(test)["tables"]
    assert "T6" in views["coverage"]["tests"]
    assert (Path(__file__).parents[1] / "src/elynx_interactive/static/views/bench_kit.js").exists()


def test_views_of_148_part2_and_predictions(tmp_path):
    """#148 part 2: the new views, the per-object list behind a confusion cell, NaN as null."""
    from conftest import write_view_bench
    from elynx_interactive import registry
    from elynx_interactive.bench import BenchFolder

    bdir = write_view_bench(tmp_path)
    folder = BenchFolder(bdir)
    want = {"confusion": ("T3", "confusion"), "roc": ("T3", "roc"), "binned": ("T5", "binned"),
            "openset": ("T9", "summary"), "drop": ("T10", "folds")}  # fmt: skip
    views = {v["name"]: v for v in registry.bench_views()}
    static = Path(__file__).parents[1] / "src/elynx_interactive/static"
    for name, (test, table) in want.items():
        v = views[name]
        assert test in v["tests"] and v["table"] == table and (static / v["module"]).exists()
        assert table in folder.test(test)["tables"]
    assert {"T4", "T8", "T9"} <= set(views["confusion"]["tests"])
    assert folder.test("T3")["predictions"] and not folder.test("T9")["predictions"]

    # one confusion cell: TDE put in KN, for rf
    fixed = {"window": "all", "level": "fine", "features": "lc", "model": "rf", "run": "transfer"}
    got = folder.predictions("T3", {**fixed, "true": "TDE", "pred": "KN"}, limit=3)
    assert got["n"] == 5 and len(got["rows"]) == 3
    p = [r["p_max"] for r in got["rows"]]
    assert p == sorted(p, reverse=True)  # most confident first
    assert {r["MODEL"] for r in got["rows"]} == {"TDE"}
    with pytest.raises(KeyError):
        folder.predictions("T9")

    client = TestClient(create_app(benchmarks=[bdir], token="t"), headers={"x-elynx-token": "t"})
    r = client.post("/api/benchmarks/0/tests/T3/predictions",
                    json={"fixed": {**fixed, "true": "KN", "pred": "KN"}})  # fmt: skip
    assert r.status_code == 200 and r.json()["n"] == 40
    assert client.post("/api/benchmarks/0/tests/T9/predictions", json={}).status_code == 404
    # T9's per_class has a NaN: it's sent as null instead of breaking the page
    rows = client.get("/api/benchmarks/0/tests/T9/tables/per_class/rows").json()
    assert [r["caught"] for r in rows if r["class"] == "Mdwarf-flare"] == [None]
    assert client.get("/api/benchmarks/0/tests/T9").status_code == 200
