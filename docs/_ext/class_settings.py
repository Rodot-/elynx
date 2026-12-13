"""Sphinx directive that shows a class config's settings, with the comments from its YAML file.

Usage in a MyST page::

    ```{class-settings} SNIa-SALT3
    ```

The table is built from ``configs/classes/<NAME>.yaml`` every time the docs are built, so it always
matches the file. The "Why" column is the comment next to (or just above) each setting in the file:
keep the reasons for a choice there, and the docs pick them up.

Comment rules:

- a comment at the end of a line belongs to that setting; a comment line just below it, indented
  further than the setting, continues it;
- comment lines just above a setting (no blank line in between) belong to that setting;
- comment lines followed by a blank line, or before the first setting, are notes about the file;
- a commented-out setting (``# key: value``) is listed as a note, as switched off.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive

CLASSES_DIR = Path(__file__).resolve().parents[2] / "configs" / "classes"

# Block mappings with more entries than this and no comments of their own are shown as one row.
COLLAPSE_OVER = 6

_KEY = re.compile(r"^(\s*)([A-Za-z0-9_+\-.]+):(?:\s+(.*))?$")
_COMMENTED_OUT = re.compile(r"^[a-z][A-Za-z0-9_]*: \S")


@dataclass
class Setting:
    """One setting from a class config."""

    path: str
    indent: int
    value: str = ""
    comment: list[str] = field(default_factory=list)
    n_children: int = 0


def _split_comment(text: str) -> tuple[str, str]:
    """Split ``value  # comment`` into its two parts (a ``#`` inside quotes is kept)."""
    quote = None
    for i, ch in enumerate(text):
        if ch in "'\"":
            quote = None if quote == ch else (quote or ch)
        elif ch == "#" and quote is None and (i == 0 or text[i - 1].isspace()):
            return text[:i].rstrip(), text[i + 1 :].strip()
    return text.rstrip(), ""


def parse_class_config(path: Path) -> tuple[list[str], list[Setting]]:
    """Read a class config, keeping each setting's comments.

    Parameters
    ----------
    path : pathlib.Path
        A ``configs/classes/*.yaml`` file.

    Returns
    -------
    notes : list of str
        Comments about the whole file (at the top, or followed by a blank line).
    settings : list of Setting
        Every setting in file order, with its dotted path, its value as written and its comments.
    """
    notes: list[str] = []
    settings: list[Setting] = []
    stack: list[Setting] = []
    pending: list[str] = []
    last: Setting | None = None
    last_had_trailing = False
    for raw in path.read_text().splitlines():
        stripped = raw.strip()
        if not stripped:
            if pending:
                notes.append(" ".join(pending))
                pending = []
            last_had_trailing = False
            continue
        indent = len(raw) - len(raw.lstrip())
        if stripped.startswith("#"):
            text = stripped.lstrip("#").strip()
            if _COMMENTED_OUT.match(text):
                setting, why = _split_comment(text)
                notes.append(f"Switched off in the file: {setting}" + (f" ({why})" if why else ""))
                continue
            if last is not None and last_had_trailing and indent > last.indent and not pending:
                last.comment[-1] += " " + text
            else:
                pending.append(text)
            continue
        if stripped.startswith("- "):
            # a block-list item: part of the setting above
            item, trailing = _split_comment(stripped[2:])
            if last is not None:
                last.value = (last.value + ", " if last.value else "") + item
                if trailing:
                    last.comment.append(trailing)
            continue
        m = _KEY.match(raw)
        if not m:
            continue
        value, trailing = _split_comment(m.group(3) or "")
        while stack and stack[-1].indent >= indent:
            stack.pop()
        if stack:
            stack[-1].n_children += 1
        prefix = stack[-1].path + "." if stack else ""
        s = Setting(path=prefix + m.group(2), indent=indent, value=value)
        if pending and not settings:
            notes.append(" ".join(pending))  # file description above the first setting
            pending = []
        if pending:
            s.comment.append(" ".join(pending))
            pending = []
        if trailing:
            s.comment.append(trailing)
        last_had_trailing = bool(trailing)
        settings.append(s)
        stack.append(s)
        last = s
    if pending:
        notes.append(" ".join(pending))
    return notes, settings


def table_rows(settings: list[Setting]) -> list[tuple[str, str, str]]:
    """Turn parsed settings into ``(setting, value, why)`` rows.

    Parents of nested settings get their own row only when they carry a comment. A long block of
    uncommented entries (such as per-template magnitude offsets) is shown as one row.
    """
    rows = []
    skip_under: str | None = None
    for s in settings:
        if s.path == "name":
            continue
        if skip_under and s.path.startswith(skip_under + "."):
            continue
        skip_under = None
        children = [c for c in settings if c.path.startswith(s.path + ".")]
        if s.value:
            rows.append((s.path, s.value, " ".join(s.comment)))
        elif s.n_children > COLLAPSE_OVER and not any(c.comment for c in children):
            rows.append((s.path, f"{s.n_children} entries (see the file)", " ".join(s.comment)))
            skip_under = s.path
        elif s.comment:
            rows.append((s.path, "", " ".join(s.comment)))
    return rows


def _cell(text: str, literal: bool = False) -> nodes.entry:
    entry = nodes.entry()
    para = nodes.paragraph()
    if text:
        para += nodes.literal(text, text) if literal else nodes.Text(text)
    entry += para
    return entry


class ClassSettings(Directive):
    """``class-settings NAME``: the settings table of ``configs/classes/NAME.yaml``."""

    required_arguments = 1
    has_content = False

    def run(self) -> list[nodes.Node]:
        """Build the table."""
        name = self.arguments[0]
        path = CLASSES_DIR / f"{name}.yaml"
        if not path.exists():
            raise self.error(f"class-settings: no class config {path.name}")
        env = self.state.document.settings.env
        env.note_dependency(str(path))
        notes, settings = parse_class_config(path)
        out: list[nodes.Node] = []
        intro = nodes.paragraph()
        intro += nodes.Text("Settings in ")
        rel = f"configs/classes/{name}.yaml"
        intro += nodes.literal(rel, rel)
        intro += nodes.Text(" (read from the file when these pages are built):")
        out.append(intro)
        for note in notes:
            out.append(nodes.block_quote("", nodes.paragraph(text=note)))
        table = nodes.table(classes=["elynx-settings"])
        group = nodes.tgroup(cols=3)
        table += group
        for width in (25, 30, 45):
            group += nodes.colspec(colwidth=width)
        head = nodes.thead()
        hrow = nodes.row()
        for title in ("Setting", "Value", "Why (comment in the file)"):
            hrow += _cell(title)
        head += hrow
        group += head
        body = nodes.tbody()
        for key, value, why in table_rows(settings):
            row = nodes.row()
            row += _cell(key, literal=True)
            row += _cell(value, literal=True)
            row += _cell(why)
            body += row
        group += body
        out.append(table)
        return out


def setup(app):  # noqa: D103
    app.add_directive("class-settings", ClassSettings)
    app.add_css_file("class_settings.css")
    return {"parallel_read_safe": True, "parallel_write_safe": True}
