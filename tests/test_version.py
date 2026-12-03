"""The version is set once, shown by the CLI and described in the changelog."""

import re

from typer.testing import CliRunner

from elynx import PROJECT_ROOT, __version__
from elynx.cli import app


def test_cli_version():
    res = CliRunner().invoke(app, ["--version"])
    assert res.exit_code == 0 and res.output.strip() == f"elynx {__version__}"


def test_changelog_has_version():
    text = (PROJECT_ROOT / "CHANGELOG.md").read_text()
    assert re.search(rf"^## {re.escape(__version__)} \(\d{{4}}-\d\d-\d\d\)$", text, re.M)
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
