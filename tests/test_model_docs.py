"""The models section (docs/models/) covers every class, and its tables read the files right.

Issue #89: every class in configs/classes/ must have a subsection on one of the docs/models/ pages,
with a ``class-settings`` table. This test fails when a class is added without one.
"""

import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "_ext"))

from class_settings import parse_class_config, table_rows  # noqa: E402

CLASS_FILES = sorted((ROOT / "configs" / "classes").glob("*.yaml"))
PAGES = sorted((ROOT / "docs" / "models").glob("*.md"))
DIRECTIVE = re.compile(r"^```\{class-settings\}\s+(\S+)\s*$", re.M)


def _documented() -> list[tuple[str, str]]:
    """(class name, page) for every settings table on the model pages."""
    return [(m.group(1), p.name) for p in PAGES for m in DIRECTIVE.finditer(p.read_text())]


def test_every_class_has_one_subsection():
    names = [n for n, _ in _documented()]
    classes = {p.stem for p in CLASS_FILES}
    missing = sorted(classes - set(names))
    assert not missing, f"classes with no subsection in docs/models/ (see its index): {missing}"
    extra = sorted(set(names) - classes)
    assert not extra, f"docs/models/ shows settings of classes that don't exist: {extra}"
    twice = sorted({n for n in names if names.count(n) > 1})
    assert not twice, f"classes with more than one settings table: {twice}"


@pytest.mark.parametrize("name,page", _documented())
def test_subsection_has_heading_and_label(name, page):
    text = (ROOT / "docs" / "models" / page).read_text()
    assert f"\n## {name}\n" in text, f"{page}: no '## {name}' heading"
    label = "model-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    assert f"({label})=" in text, f"{page}: no ({label})= label above '## {name}'"


@pytest.mark.parametrize("path", CLASS_FILES, ids=lambda p: p.stem)
def test_parser_reads_every_setting(path):
    notes, settings = parse_class_config(path)
    data = yaml.safe_load(path.read_text())
    top = {s.path for s in settings if "." not in s.path}
    assert top == set(data), "top-level settings differ from what YAML reads"
    for s in settings:
        node = data
        for part in s.path.split("."):
            node = node[part if part in node else int(part)]
        if s.value:  # a value written on the line: it must load to the same thing
            assert yaml.safe_load(s.value) == node, s.path
    assert table_rows(settings), "empty settings table"


def test_comment_rules(tmp_path):
    p = tmp_path / "X.yaml"
    p.write_text(
        "# what this class is\n"
        "name: X\n"
        "\n"
        "# a note about the file\n"
        "\n"
        "model:\n"
        "  # above the setting\n"
        "  MB: -19.0   # on the line\n"
        "              # continued\n"
        "  sigma: 0.1\n"
        "# psb_boost: {factor: 40}   # off for now\n"
        "rate: {model: md14, r0: 1.0e-6}\n"
    )
    notes, settings = parse_class_config(p)
    assert notes[0] == "what this class is"
    assert "a note about the file" in notes
    off = [n for n in notes if n.startswith("Switched off in the file: psb_boost")]
    assert off and "off for now" in off[0]
    rows = {k: (v, why) for k, v, why in table_rows(settings)}
    assert "name" not in rows
    assert rows["model.MB"] == ("-19.0", "above the setting on the line continued")
    assert rows["model.sigma"] == ("0.1", "")
    assert rows["rate"][1] == ""
