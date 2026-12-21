"""The static files: every page and import exists, and nothing loads from the internet."""

import re
from pathlib import Path

from elynx_interactive import registry

STATIC = Path(__file__).resolve().parents[1] / "src" / "elynx_interactive" / "static"


def test_pages_exist():
    for p in registry.pages():
        assert (STATIC / p["module"]).is_file(), p


def test_imports_resolve():
    for f in [*STATIC.glob("*.js"), *STATIC.glob("views/*.js")]:
        # import ... from "x" at the start of a line, or import("x") (not "from" inside a string)
        pattern = r"""(?:^\s*import\b[^;"']*?\bfrom|import\()\s*["']([^"']+)["']"""
        for target in re.findall(pattern, f.read_text(), flags=re.MULTILINE):
            if target.endswith("/"):
                continue  # "/static/" + page.module: checked by test_pages_exist
            path = (
                STATIC / target.removeprefix("/static/")
                if target.startswith("/")
                else f.parent / target
            )
            assert path.resolve().is_file(), f"{f.name} imports {target}"


def test_nothing_from_the_internet():
    for f in [
        STATIC / "index.html",
        *STATIC.glob("*.js"),
        *STATIC.glob("views/*.js"),
        STATIC / "style.css",
    ]:
        assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", f.read_text()), f.name
        assert "cdn." not in f.read_text(), f.name


def test_vendored_files_listed():
    listed = (STATIC.parents[2] / "THIRD_PARTY.md").read_text()
    for f in (STATIC / "vendor").iterdir():
        if f.suffix == ".js":
            assert f"static/vendor/{f.name}" in listed, f.name
    html = (STATIC / "index.html").read_text()
    assert all(f"/static/vendor/{f.name}" in html for f in (STATIC / "vendor").glob("*.js"))
