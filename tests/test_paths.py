"""`elynx paths`: the folders in use, and a warning for library caches outside the data folder."""

from typer.testing import CliRunner

from elynx import CACHE_DIR, CACHE_VARIABLES, PATH_SETTINGS
from elynx.cli import app


def test_paths_lists_folders_and_caches(monkeypatch):
    for var in CACHE_VARIABLES:  # the defaults: all inside the data folder
        monkeypatch.delenv(var, raising=False)
        default = {"XDG_CACHE_HOME": CACHE_DIR}.get(var)
        monkeypatch.setenv(var, str(default or CACHE_DIR / var.lower()))
    out = CliRunner().invoke(app, ["paths"]).output
    for var in list(PATH_SETTINGS) + list(CACHE_VARIABLES):
        assert var in out
    assert "outside the data folder" not in out and "Warning" not in out


def test_paths_warns_about_caches_left_behind(monkeypatch, tmp_path):
    for var in CACHE_VARIABLES:
        monkeypatch.setenv(var, str(CACHE_DIR / var.lower()))
    monkeypatch.setenv("SNCOSMO_DATA_DIR", str(tmp_path / "old_data" / "cache" / "sncosmo"))
    out = CliRunner().invoke(app, ["paths"]).output
    assert "SNCOSMO_DATA_DIR" in out.split("Warning")[1]
    assert out.count("(outside the data folder)") == 1
