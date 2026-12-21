"""LaTeX exports: every kind, every installed journal style, the API, permissions and the CLI."""

import json
import re
import shutil

import pytest
from elynx_interactive import latex
from elynx_interactive.data import Dataset
from elynx_interactive.server import create_app
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import elynx
from elynx import CONFIG_DIR
from elynx.cli import app as cli

TOKEN, AGENT = "t", "a"


@pytest.fixture(autouse=True)
def _dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ELYNX_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setattr(elynx, "OUTPUT_DIR", tmp_path / "out")


@pytest.fixture
def views(tiny, bench_dir):
    snid = str(Dataset(tiny).column("SNID")[0])
    return {
        "dataset": {"kind": "dataset", "dataset": str(tiny)},
        "columns": {"kind": "columns", "dataset": str(tiny), "snids": [snid],
                    "columns": ["SNID", "MODEL", "REDSHIFT_FINAL", "RA"]},
        "figure": {"kind": "figure", "dataset": str(tiny), "view": {"x": "SKY", "color": "GROUP"}},
        "object": {"kind": "object", "dataset": str(tiny), "snid": snid},
        "bench": {"kind": "bench", "benchmarks": str(bench_dir), "test": "T3", "table": "runs"},
        "runfile": {"kind": "runfile", "run_file": str(CONFIG_DIR / "runs" / "test_100.yaml")},
    }  # fmt: skip


def test_every_kind_is_tested(views):
    assert set(views) == set(latex.KINDS) == set(latex.EXPORTERS)


def test_numbers_and_names():
    assert latex.fmt(0.2) == "0.200" and latex.fmt(1234) == "1{,}234" and latex.fmt(None) == "--"
    assert latex.fmt(float("nan")) == "--" and latex.fmt(12.0) == "12"
    assert latex.tex("a_b & 50%") == r"a\_b \& 50\%"
    name = latex.macro_name("T3", "balanced_accuracy", "30d", "rf")
    assert re.fullmatch(r"[A-Za-z]+", name) and "Three" in name and "ThirtyD" not in name


def test_styles_say_what_to_install():
    st = latex.styles()
    assert set(st) == {*latex.STYLES, "siunitx"}
    for s in st.values():
        assert s["install"] and isinstance(s["available"], bool)


@pytest.mark.parametrize("style", list(latex.STYLES))
def test_every_kind_compiles(views, style, tmp_path):
    """Each kind in each style: the files are made; preview.tex compiles where the class exists."""
    st = latex.styles()[style]
    for kind, view in views.items():
        ex = latex.make(view, style, siunitx=True)
        assert "preview.tex" in ex.files and "README.md" in ex.files and "view.json" in ex.files
        assert all(f"{i}.tex" in ex.files for i in ex.inputs)
        if kind in ("figure", "object"):
            assert any(n.endswith(".pdf") for n in ex.files)
        if kind == "bench":
            assert r"\newcommand" in ex.files["macros.tex"]
        out = latex.write(ex, tmp_path / f"{style}_{kind}")
        if not st["available"]:
            assert any(st["install"] in n for n in ex.notes)  # says what to install
            continue
        if not shutil.which("pdflatex"):
            pytest.skip("pdflatex not installed")
        r = latex.compile_preview(out)
        assert r["ok"], (kind, r["errors"])


def test_dataset_export_cites_the_models(views):
    ex = latex.make(views["dataset"], "aastex")
    assert r"\citep{kasen2017}" in ex.files["classes.tex"]  # KN_K17's row in docs/classes.md
    assert "@ARTICLE{kasen2017," in ex.files["references.bib"]
    assert "dai2026" in ex.files["references.bib"]  # LightCurveLynx, always
    assert ex.files["classes.tex"].startswith("% Made by elynx")


def test_write_refuses_to_replace(views, tmp_path):
    ex = latex.make(views["runfile"], "plain")
    latex.write(ex, tmp_path / "x")
    with pytest.raises(FileExistsError):
        latex.write(ex, tmp_path / "x")
    latex.write(ex, tmp_path / "x", overwrite=True)
    with pytest.raises(ValueError):
        latex.default_folder("../bad")


def test_api_preview_write_zip_and_permissions(tiny, bench_dir, tmp_path):
    app = create_app([tiny], TOKEN, benchmarks=[bench_dir], agent_token=AGENT)
    user = TestClient(app, headers={"x-elynx-token": TOKEN})
    agent = TestClient(app, headers={"x-elynx-agent-token": AGENT})
    assert set(user.get("/api/export/styles").json()["kinds"]) == set(latex.KINDS)
    body = {"view": {"kind": "dataset", "dataset": 0}, "style": "plain", "name": "tables"}
    prev = user.post("/api/export/preview", json=body).json()
    assert "classes.tex" in {f["name"] for f in prev["files"]}
    assert agent.post("/api/export/preview", json=body).status_code == 200  # reading needs no box
    # writing: an assistant needs latex_exports
    assert agent.post("/api/export", json=body).status_code == 403
    user.put("/api/settings/agents", json={"values": {"enabled": True, "latex_exports": True}})
    r = agent.post("/api/export", json=body).json()
    assert r["folder"].endswith("exports/latex/tables") and "classes.tex" in r["files"]
    # replacing needs delete_overwrite too
    assert agent.post("/api/export", json=body).json()["exists"] is True
    r = agent.post("/api/export", json={**body, "overwrite": True})
    assert r.status_code == 403 and r.json()["detail"].endswith("delete_overwrite")
    # bench by folder index; zip only of exported folders
    b = {"view": {"kind": "bench", "benchmarks": 0, "test": "T3", "table": "runs"},
         "style": "plain", "name": "t3"}  # fmt: skip
    folder = user.post("/api/export", json=b).json()["folder"]
    z = user.get("/api/export/zip", params={"folder": folder})
    assert z.status_code == 200 and z.content[:2] == b"PK"
    assert user.get("/api/export/zip", params={"folder": str(tmp_path)}).status_code == 404
    assert user.post("/api/export/preview", json={"view": {"kind": "nope"}}).status_code == 400


def test_cli_remakes_from_view_json(views, tmp_path):
    runner = CliRunner()
    r = runner.invoke(cli, ["export-latex", "--styles"])
    assert r.exit_code == 0 and "aastex" in r.output and "plain" in r.output
    first = latex.write(latex.make(views["runfile"], "mnras"), tmp_path / "first")
    view = json.loads((first / "view.json").read_text())
    assert view["style"] == "mnras"
    r = runner.invoke(
        cli, ["export-latex", str(first / "view.json"), "-o", str(tmp_path / "again")]
    )
    assert r.exit_code == 0, r.output
    a = (first / "settings.tex").read_text().split("\n", 3)[3]  # without the dated header
    b = (tmp_path / "again" / "settings.tex").read_text().split("\n", 3)[3]
    assert a == b
