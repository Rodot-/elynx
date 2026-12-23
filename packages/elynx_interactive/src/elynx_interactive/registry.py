"""Registries: pages and exporters register here, so new ones appear without changing others.

Later steps add benchmark views, launchers and agent permissions the same way (#144, rule 6).
"""

from __future__ import annotations

from pathlib import Path

_PAGES: list[dict] = []
_EXPORTERS: list[dict] = []
_BENCH_VIEWS: list[dict] = []


def add_page(
    name: str, title: str, module: str, order: int = 100, needs_dataset: bool = True
) -> None:
    """Register a page: its name, menu title and JavaScript module under ``static/``.

    ``needs_dataset``: the page shows only once a dataset is open (False: it has its own folders,
    like the benchmark pages).
    """
    if any(p["name"] == name for p in _PAGES):
        return
    _PAGES.append(
        {
            "name": name,
            "title": title,
            "module": module,
            "order": order,
            "needs_dataset": needs_dataset,
        }
    )


def add_bench_view(name: str, title: str, module: str, tests: list[str], table: str) -> None:
    """Register a custom view for benchmark tests (the generic view works for every test).

    Parameters
    ----------
    name, title : str
    module : str
        JavaScript module under ``static/``; it exports ``render(root, ctx)``.
    tests : list of str
        Test folder names it applies to (``T3``, ``T8nn``...).
    table : str
        The ``results`` table it reads.
    """
    if any(v["name"] == name for v in _BENCH_VIEWS):
        return
    _BENCH_VIEWS.append(
        {"name": name, "title": title, "module": module, "tests": list(tests), "table": table}
    )


def bench_views(test: str | None = None) -> list[dict]:
    """The registered benchmark views (for one test, if given)."""
    return [dict(v) for v in _BENCH_VIEWS if test is None or test in v["tests"]]


def pages() -> list[dict]:
    """The registered pages, in menu order."""
    return sorted(_PAGES, key=lambda p: p["order"])


def add_exporter(name: str, title: str, command: str, needs: str = "", note: str = "") -> None:
    """Register an export.

    ``command`` may use ``{path}`` (the dataset), ``{ids}`` (the file of selected object ids) and
    ``{out}`` (the selection's own dataset folder).
    """
    if any(e["name"] == name for e in _EXPORTERS):
        return
    _EXPORTERS.append(
        {"name": name, "title": title, "command": command, "needs": needs, "note": note}
    )


def exporters() -> list[dict]:
    """The registered exporters."""
    return list(_EXPORTERS)


def export_commands(path: Path, ids_file: str) -> list[dict]:
    """Every exporter's command for a dataset and a file of selected object ids."""
    out = []
    for e in _EXPORTERS:
        cmd = e["command"].format(path=path, ids=ids_file, out="SELECTION")
        out.append({**e, "command": cmd})
    return out


# ---------------------------------------------------------------------------- built-in pages
add_page("datasets", "Datasets", "views/datasets.js", 10)
add_page("explorer", "Explorer", "views/explorer.js", 20)
add_page("benchmarks", "Benchmarks", "views/benchmarks.js", 30, needs_dataset=False)
add_page("runs", "Runs", "views/runs.js", 40, needs_dataset=False)
add_page("builder", "New run", "views/builder.js", 50, needs_dataset=False)
add_page("settings", "Settings", "views/settings.js", 90, needs_dataset=False)

# ---------------------------------------------------------------------------- benchmark views
add_bench_view("gap_closed", "Gap closed", "views/bench_gap.js", ["T3"], "gap_closed")
add_bench_view(
    "survey_matrix", "Held-out survey × training", "views/bench_matrix.js", ["T8", "T8nn"], "runs"
)
# #148 part 1: views of numbers the tests already store
add_bench_view("class_heatmap", "Per-class heatmap", "views/bench_heatmap.js", ["T3"], "per_class")
add_bench_view(
    "precision_recall", "Precision vs recall", "views/bench_precrecall.js", ["T3"], "per_class"
)
add_bench_view("by_window", "Score vs window", "views/bench_window.js", ["T3"], "runs")
add_bench_view("forecast", "Forecast error", "views/bench_horizon.js", ["T7"], "runs")
add_bench_view("coverage", "Coverage", "views/bench_coverage.js", ["T5nn", "T6"], "runs")
add_bench_view("forest", "elynx vs ELAsTiCC", "views/bench_forest.js", ["T1"], "by_class")
add_bench_view("leakage", "Feature leakage", "views/bench_leakage.js", ["T2"], "by_class")
add_bench_view(
    "seed_spread", "Seed spread", "views/bench_seeds.js",
    ["T3", "T4", "T5", "T5nn", "T6", "T7", "T8", "T8nn", "T12"], "runs",
)  # fmt: skip
# #148 part 2: views of the numbers the tests store from now on, and of T5, T9 and T10
add_bench_view(
    "confusion", "Confusion matrix", "views/bench_confusion.js", ["T3", "T4", "T8", "T9", "T12"],
    "confusion",
)  # fmt: skip
add_bench_view("roc", "ROC curves", "views/bench_roc.js", ["T3", "T9"], "roc")
add_bench_view("binned", "Score vs redshift", "views/bench_binned.js", ["T5"], "binned")
add_bench_view("openset", "Unknown classes", "views/bench_openset.js", ["T9"], "summary")
add_bench_view("drop", "Drop per family", "views/bench_drop.js", ["T10", "T10nn"], "folds")

# ---------------------------------------------------------------------------- built-in exports
# A selection becomes a small dataset first (`elynx subset --ids`); every other export then runs on
# that folder ({out}), so no export command needs to know about selections.
add_exporter(
    "subset",
    "Smaller dataset with only the selection (do this first)",
    "elynx subset {path} {out} --ids {ids}",
    note="A new dataset folder with only the selected objects (Parquet).",
)
add_exporter(
    "hats",
    "HATS catalogue (for LSDB)",
    "elynx export-hats {out} {out}_HATS",
    needs="elynx_data[hats]",
)
add_exporter("dozynki", "dozynki training files", "elynx export-dozynki {out} {out}_DOZYNKI")
add_exporter(
    "alerts",
    "ELAsTiCC-style alerts and DIA tables",
    "elynx alerts {out} -o {out}_ALERTS",
    needs="fastavro",
)
add_exporter(
    "seldon",
    "SELDON training file (LSST)",
    "python scripts/to_seldon_parquet.py {out} -o {out}_seldon.parquet",
    note="Run from the elynx folder.",
)
