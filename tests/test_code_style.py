"""Code style: ruff and mypy pass, and the user-facing API has numpy docstrings and type hints.

"User-facing" means the modules listed in docs/api.rst (all of elynx_data's public modules and
the simulator's documented ones). ruff and mypy are only run when they are installed.
"""

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# overrides described once on their base class (Transform.__call__, Target.__call__, Target.setup)
DOCUMENTED_ON_BASE = {"__call__", "setup"}


def _tool(name):
    here = Path(sys.executable).parent / name
    return str(here) if here.exists() else shutil.which(name)


def _run(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("args", [["check", "."], ["format", "--check", "."]], ids=str)
def test_ruff(args):
    ruff = _tool("ruff")
    if ruff is None:
        pytest.skip("ruff is not installed")
    r = _run(ruff, *args)
    assert r.returncode == 0, r.stdout + r.stderr


def test_mypy():
    mypy = _tool("mypy")
    if mypy is None:
        pytest.skip("mypy is not installed")
    r = _run(mypy)
    assert r.returncode == 0, r.stdout + r.stderr


def _modules():
    """{module: names listed with :members:, or None for every public name} from docs/api.rst."""
    api = (ROOT / "docs" / "api.rst").read_text()
    out = {}
    for m in re.finditer(r"\.\. automodule:: (\S+)\n   :members:(.*)", api):
        names = [x.strip() for x in m.group(2).split(",") if x.strip()]
        out[m.group(1)] = names or None
    return out


def _path(mod):
    base = (
        ROOT / "packages" / "elynx_data" / "src" if mod.startswith("elynx_data") else ROOT / "src"
    )
    return base / (mod.replace(".", "/") + ".py")


def _items():
    """(name, node, is_override) for every documented function, class and public method."""
    for mod, only in _modules().items():
        tree = ast.parse(_path(mod).read_text())
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name.startswith("_"):
                continue
            if only and node.name not in only:
                continue
            yield f"{mod}.{node.name}", node, False
            if isinstance(node, ast.ClassDef):
                base_names = {getattr(b, "id", "") for b in node.bases}
                for sub in node.body:
                    if not isinstance(sub, ast.FunctionDef):
                        continue
                    if sub.name.startswith("_") and sub.name not in ("__init__", "__call__"):
                        continue
                    override = sub.name in DOCUMENTED_ON_BASE and bool(base_names - {"object"})
                    yield f"{mod}.{node.name}.{sub.name}", sub, override


def _args(fn):
    a = fn.args
    out = [x for x in a.posonlyargs + a.args + a.kwonlyargs if x.arg not in ("self", "cls")]
    return out + [x for x in (a.vararg, a.kwarg) if x is not None]


def test_api_is_found():
    assert len(list(_items())) > 200


def test_docstrings():
    """Every item has a docstring; with parameters, a numpy Parameters section (class: in the
    class docstring)."""
    bad = []
    for name, node, override in _items():
        if name.endswith(".__init__") or override:
            continue
        doc = ast.get_docstring(node) or ""
        if not doc:
            bad.append(f"{name}: no docstring")
            continue
        fn = node
        if isinstance(node, ast.ClassDef):
            fn = next((s for s in node.body if getattr(s, "name", "") == "__init__"), None)
        if fn is not None and _args(fn) and not re.search(r"^\s*Parameters\n\s*-{3,}", doc, re.M):
            bad.append(f"{name}: no Parameters section")
    assert not bad, "\n".join(bad)


def test_type_hints():
    """Every parameter and return value of the documented functions and methods has a hint."""
    bad = []
    for name, node, _ in _items():
        if isinstance(node, ast.ClassDef):
            continue
        missing = [x.arg for x in _args(node) if x.annotation is None]
        if node.returns is None and node.name != "__init__":
            missing.append("return")
        if missing:
            bad.append(f"{name}: {', '.join(missing)}")
    assert not bad, "\n".join(bad)
