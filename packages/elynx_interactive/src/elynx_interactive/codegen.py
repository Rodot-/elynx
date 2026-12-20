"""Copy as code: Python that reproduces a dashboard view with ``elynx_data``."""

from __future__ import annotations

from pathlib import Path


def _filter_lines(filters: list[dict]) -> list[str]:
    out = []
    for f in filters or []:
        c = f["column"]
        col = 't["MODEL"]' if c == "MODEL" else f"t[{c!r}]"
        if "values" in f:
            out.append(f"t = t[{col}.astype(str).isin({[str(v) for v in f['values']]!r})]")
        else:
            if f.get("min") is not None:
                out.append(f"t = t[{col} >= {float(f['min'])!r}]")
            if f.get("max") is not None:
                out.append(f"t = t[{col} <= {float(f['max'])!r}]")
    return out


def view_code(dataset: Path, view: dict) -> str:
    """Python (pandas + matplotlib) that makes the same plot as a view.

    Parameters
    ----------
    dataset : Path
        The dataset folder.
    view : dict
        The view state: ``x`` (a column, or ``"SKY"``), ``y``, ``color``, ``filters``.

    Returns
    -------
    str
        A runnable script.
    """
    x, y, color = view.get("x", "SKY"), view.get("y"), view.get("color") or "MODEL"
    filters = view.get("filters") or []
    cols = sorted(
        {
            c
            for c in [x, y, color, *(f["column"] for f in filters)]
            if c and c not in ("SKY", "MODEL", "GROUP")
        }
        | ({"RA", "DEC"} if x == "SKY" else set())
    )
    uses_group = "GROUP" in (x, y, color, *(f["column"] for f in filters))
    lines = [
        "# Made by the elynx dashboard (copy as code). Needs elynx_data, pandas and matplotlib.",
        "import matplotlib.pyplot as plt",
        "import numpy as np",
        "",
        "from elynx_data.catalog import Catalog",
        "",
        f"cat = Catalog.open({str(dataset)!r}, columns={cols!r})",
        "t = cat.table",
        *(
            [
                "from elynx_data.benchmarks.classes import BenchClassMap",
                "",
                "groups = BenchClassMap.load(None).group_of('elynx')  # model -> broad class",
                't["GROUP"] = t["MODEL"].map(lambda m: groups.get(m, m))',
            ]
            if uses_group
            else []
        ),
        *_filter_lines(filters),
        'print(len(t), "objects")',
        "",
    ]
    if x == "SKY":
        lines += [
            "fig = plt.figure(figsize=(10, 5))",
            'ax = fig.add_subplot(projection="mollweide")',
            "ra = np.radians(((t['RA'] - 180) % 360) - 180)",
            "xs, ys = -ra, np.radians(t['DEC'])  # RA increases to the left, as on the sky",
        ]
    else:
        lines += [
            "fig, ax = plt.subplots(figsize=(8, 6))",
            f"xs, ys = t[{x!r}], " + (f"t[{y!r}]" if y else "np.zeros(len(t))"),
            f"ax.set_xlabel({x!r})",
        ]
        if y:
            lines.append(f"ax.set_ylabel({y!r})")
    if color in ("MODEL", "GROUP") or view.get("color_type") == "text":
        lines += [
            f"for name, g in t.groupby({color!r}):",
            "    ax.scatter(xs[g.index], ys[g.index], s=2, label=name)",
            'ax.legend(markerscale=4, fontsize="small", ncol=2)',
        ]
    else:
        lines += [
            f"sc = ax.scatter(xs, ys, s=2, c=t[{color!r}], cmap='viridis')",
            f"fig.colorbar(sc, label={color!r})",
        ]
    lines += ["ax.grid(alpha=0.3)", "plt.show()", ""]
    return "\n".join(lines)
