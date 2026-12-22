"""Reading benchmark results (``elynx bench``) for the dashboard, read-only.

A benchmark folder holds one sub-folder per test (``T1`` ... ``T9``, ``T5nn`` and so on), each with
``results.json`` (``provenance`` plus ``results``), ``report.md`` and ``figures/``. Every
``results`` entry that is a list of rows is a *table*; columns holding text are *labels* (model,
run, survey...), columns holding numbers are *metrics*. Nothing here knows a test by name, so new
tests appear without changes (design rule 7 of #144); custom views register in ``registry.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

# Number columns that say which run a row is, not how well it did.
NOT_METRICS = {"seed"}
FILE_TYPES = {".png", ".svg", ".jpg", ".jpeg", ".pdf", ".md", ".json"}


def is_test_folder(path: Path) -> bool:
    """Whether a folder is one benchmark test (has ``results.json``)."""
    return (path / "results.json").is_file()


def is_benchmark_folder(path: Path) -> bool:
    """Whether a folder holds benchmark tests (sub-folders with ``results.json``)."""
    if not path.is_dir():
        return False
    try:
        return any(is_test_folder(d) for d in path.iterdir() if d.is_dir())
    except OSError:
        return False


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(float(v)) else None


def _tables(results: dict) -> dict[str, list[dict]]:
    return {
        k: v
        for k, v in results.items()
        if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)
    }


def describe_table(rows: list[dict]) -> dict:
    """Label and metric columns of a table, with each label's values (in first-seen order).

    Parameters
    ----------
    rows : list of dict

    Returns
    -------
    dict
        ``rows`` (count), ``labels`` (list of {name, values}), ``metrics`` (names) and ``first``
        (the first row's labels, a combination that exists).
    """
    names: list[str] = []
    for r in rows:
        for k in r:
            if k not in names:
                names.append(k)
    labels, metrics = [], []
    for n in names:
        vals = [r.get(n) for r in rows if r.get(n) is not None]
        if vals and all(isinstance(v, str) for v in vals):
            labels.append({"name": n, "values": list(dict.fromkeys(vals))})
        elif vals and n not in NOT_METRICS and all(_num(v) is not None for v in vals):
            metrics.append(n)
    first = {lab["name"]: rows[0][lab["name"]] for lab in labels if lab["name"] in rows[0]}
    return {"rows": len(rows), "labels": labels, "metrics": metrics, "first": first}


def aggregate(
    rows: list[dict],
    metric: str,
    group: str | None = None,
    color: str | None = None,
    fixed: dict[str, str] | None = None,
) -> list[dict]:
    """Mean, lowest and highest of a metric per (group, colour), after fixing other labels.

    Rows that differ only in columns not named here (usually the seed) are averaged, so the
    caller should fix every other label to one value (``fixed``) unless it means to average
    over it.

    Parameters
    ----------
    rows : list of dict
    metric : str
    group, color : str, optional
        Label columns for the x-axis and for the colour.
    fixed : dict, optional
        ``{label: value}``: keep only rows with these values. A value ``"*"`` keeps all. A row
        without that label is kept (some tables mix kinds of rows, like T7's tasks).

    Returns
    -------
    list of dict
        ``group``, ``color``, ``mean``, ``min``, ``max``, ``n`` (rows averaged), in first-seen
        order.
    """
    fixed = {k: v for k, v in (fixed or {}).items() if v not in (None, "", "*")}
    cells: dict[tuple, list[float]] = {}
    for r in rows:
        if any(r.get(k) is not None and str(r[k]) != str(v) for k, v in fixed.items()):
            continue
        x = _num(r.get(metric))
        if x is None:
            continue
        key = (str(r.get(group)) if group else "", str(r.get(color)) if color else "")
        cells.setdefault(key, []).append(x)
    out = []
    for (g, c), xs in cells.items():
        out.append(
            {
                "group": g,
                "color": c,
                "mean": sum(xs) / len(xs),
                "min": min(xs),
                "max": max(xs),
                "n": len(xs),
            }
        )
    return out


_TEX = {
    "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}",
}  # fmt: skip


def _tex(s: Any) -> str:
    return "".join(_TEX.get(ch, ch) for ch in str(s))


def latex_table(cells: list[dict], metric: str, group: str | None, color: str | None) -> str:
    """An aggregated table as a LaTeX ``tabular`` (booktabs): groups in rows, colours in columns.

    Each cell is the mean; when several rows were averaged, the range follows in brackets.

    Parameters
    ----------
    cells : list of dict
        From :func:`aggregate`.
    metric, group, color : str

    Returns
    -------
    str
    """
    groups = list(dict.fromkeys(c["group"] for c in cells))
    colors = list(dict.fromkeys(c["color"] for c in cells))
    look = {(c["group"], c["color"]): c for c in cells}

    def cell(c: dict | None) -> str:
        if c is None:
            return "--"
        s = f"{c['mean']:.3f}"
        if c["n"] > 1:
            s += f" [{c['min']:.3f}, {c['max']:.3f}]"
        return s

    head = [_tex(group or "")] + [_tex(c) if c else _tex(metric) for c in colors]
    lines = [
        "% elynx dashboard: " + _tex(metric) + "; mean over rows [lowest, highest]",
        r"\begin{tabular}{l" + "c" * len(colors) + "}",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule",
    ]
    for g in groups:
        lines.append(" & ".join([_tex(g)] + [cell(look.get((g, c))) for c in colors]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_code(results_file: Path, table: str, view: dict) -> str:
    """Python (pandas) that makes the same aggregated table from ``results.json``.

    Parameters
    ----------
    results_file : Path
    table : str
    view : dict
        ``metric``, ``group``, ``color``, ``fixed``.

    Returns
    -------
    str
    """
    metric = view.get("metric")
    keys = [k for k in (view.get("group"), view.get("color")) if k]
    fixed = {k: v for k, v in (view.get("fixed") or {}).items() if v not in (None, "", "*")}
    lines = [
        "# Made by the elynx dashboard: one benchmark table, as in the page.",
        "import json",
        "",
        "import pandas as pd",
        "",
        f"results = json.load(open({str(results_file)!r}))",
        f"df = pd.DataFrame(results['results'][{table!r}])",
    ]
    for k, v in fixed.items():
        lines.append(f"df = df[df[{k!r}].astype(str) == {v!r}]")
    if keys:
        lines.append(
            f"table = df.groupby({keys!r}, sort=False)[{metric!r}].agg(['mean', 'min', 'max', "
            "'count'])"
        )
    else:
        lines.append(f"table = df[{metric!r}].agg(['mean', 'min', 'max', 'count'])")
    lines += ["print(table)", ""]
    return "\n".join(lines)


class BenchFolder:
    """A folder of benchmark tests, opened read-only.

    Parameters
    ----------
    path : str or Path
        A benchmark folder (``<out>/<name>``), or one test's folder.
    """

    def __init__(self, path: str | Path):
        p = Path(path).expanduser().resolve()
        if is_test_folder(p) and not is_benchmark_folder(p):
            self.tests_root, single = p.parent, [p.name]
        elif is_benchmark_folder(p):
            self.tests_root, single = p, None
        else:
            raise FileNotFoundError(f"{p}: no benchmark results (T*/results.json) here")
        self.path = p
        self.name = p.name
        self._only = single

    def tests(self) -> list[str]:
        """The test folders, in natural order (T1, T2, ..., T10)."""
        if self._only:
            return list(self._only)
        names = [d.name for d in self.tests_root.iterdir() if d.is_dir() and is_test_folder(d)]

        def key(n: str) -> tuple:
            digits = "".join(ch for ch in n[1:] if ch.isdigit())
            return (int(digits) if digits else 10**6, n)

        return sorted(names, key=key)

    def _dir(self, test: str) -> Path:
        if test not in self.tests():
            raise KeyError(f"no test {test!r} in {self.name}")
        return self.tests_root / test

    def results(self, test: str) -> dict:
        """A test's whole ``results.json`` (NaN and infinity read as None, which JSON can send)."""
        text = (self._dir(test) / "results.json").read_text()
        return json.loads(text, parse_constant=lambda _: None)

    def summary(self) -> dict:
        """Every test with when it ran, the code version, the datasets and its tables."""
        tests = []
        for t in self.tests():
            d = self.results(t)
            prov = d.get("provenance") or {}
            tables = _tables(d.get("results") or {})
            report = self._dir(t) / "report.md"
            title = t
            if report.is_file():
                first = report.read_text().splitlines()[:1]
                if first and first[0].startswith("# "):
                    title = first[0][2:].strip()
            figs = self._dir(t) / "figures"
            tests.append(
                {
                    "name": t,
                    "title": title,
                    "created": prov.get("created"),
                    "git": prov.get("git"),
                    "datasets": {
                        k: (v or {}).get("genversion")
                        for k, v in (prov.get("datasets") or {}).items()
                    },
                    "tables": {k: len(v) for k, v in tables.items()},
                    "figures": len(list(figs.glob("*.png"))) if figs.is_dir() else 0,
                }
            )
        return {"name": self.name, "path": str(self.path), "tests": tests}

    def test(self, test: str) -> dict:
        """One test: provenance, its tables described, other numbers, figures and the report."""
        d = self.results(test)
        res = d.get("results") or {}
        tables = _tables(res)
        figs = self._dir(test) / "figures"
        report = self._dir(test) / "report.md"
        return {
            "name": test,
            "provenance": d.get("provenance") or {},
            "tables": {k: describe_table(v) for k, v in tables.items()},
            "other": {k: v for k, v in res.items() if k not in tables},
            "figures": sorted(f.name for f in figs.iterdir() if f.suffix.lower() in FILE_TYPES)
            if figs.is_dir()
            else [],
            "report_html": render_report(report.read_text()) if report.is_file() else None,
            "predictions": (self._dir(test) / "predictions.parquet").is_file(),
        }

    def rows(self, test: str, table: str) -> list[dict]:
        """A table's rows."""
        tables = _tables(self.results(test).get("results") or {})
        if table not in tables:
            raise KeyError(f"no table {table!r} in {test}")
        return tables[table]

    def predictions(self, test: str, fixed: dict | None = None, limit: int = 500) -> dict:
        """Rows of a test's ``predictions.parquet`` (one per test object) matching ``fixed``.

        Parameters
        ----------
        test : str
        fixed : dict, optional
            Column -> value; only rows with these values (for example a setting plus ``true``
            and ``pred``, one confusion-matrix cell).
        limit : int, optional
            At most this many rows are returned.

        Returns
        -------
        dict
            ``n`` (all matching rows), ``rows`` (at most ``limit``) and ``columns``.
        """
        import pyarrow.parquet as pq

        path = self._dir(test) / "predictions.parquet"
        if not path.is_file():
            raise KeyError(f"{test} has no predictions.parquet (rerun it to make one)")
        names = pq.read_schema(path).names
        filters = [(k, "=", str(v)) for k, v in (fixed or {}).items() if k in names]
        df = pq.read_table(path, filters=filters or None).to_pandas()
        for c in df.columns:
            if str(df[c].dtype) == "category":
                df[c] = df[c].astype(str)
        if "p_max" in df:
            df = df.sort_values("p_max", ascending=False)
        head = df.head(max(int(limit), 0))
        rows = json.loads(head.to_json(orient="records"))
        return {"n": int(len(df)), "rows": rows, "columns": list(df.columns)}

    def file(self, test: str, name: str) -> Path:
        """A file inside a test's folder (figures, report), never outside it."""
        base = self._dir(test).resolve()
        p = (base / name).resolve()
        if not p.is_relative_to(base) or p.suffix.lower() not in FILE_TYPES or not p.is_file():
            raise KeyError(f"no file {name!r} in {test}")
        return p


def render_report(text: str) -> str:
    """``report.md`` as HTML (tables on, raw HTML off, so a report can't inject scripts).

    Relative image links (``figures/x.png``) stay relative; the page points them at the API.
    """
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    return md.render(text)
