"""Copy as code: Python that reproduces a dashboard view with ``elynx_data``."""

from __future__ import annotations

from pathlib import Path

UNARY_CODE = {
    "log10": "np.log10(np.where({a} > 0, {a}, np.nan))",
    "ln": "np.log(np.where({a} > 0, {a}, np.nan))",
    "sqrt": "np.sqrt(np.where({a} >= 0, {a}, np.nan))",
    "abs": "np.abs({a})",
    "neg": "-({a})",
    "pow10": "10.0 ** ({a})",
}
BINARY_CODE = {
    "+": "({a} + {b})",
    "-": "({a} - {b})",
    "*": "({a} * {b})",
    "/": "({a} / np.where(np.asarray({b}) == 0, np.nan, {b}))",
    "**": "({a} ** {b})",
    "min": "np.fmin({a}, {b})",
    "max": "np.fmax({a}, {b})",
    "and": "both(({a}) != 0, ({b}) != 0, {a}, {b})",
    "or": "either(({a}) != 0, ({b}) != 0, {a}, {b})",
}
COMPARE = {">", ">=", "<", "<=", "==", "!="}
HELPERS = [
    "def num(c):",
    '    """A column as floats, missing values (NaN, -999 or -9 fillers) as NaN."""',
    "    v = t[c].to_numpy(float)",
    "    return np.where(is_missing(c, v), np.nan, v)",
    "",
    "",
    "def cmp(ok, a, b):",
    '    """A comparison as 1/0, missing where either side is missing."""',
    "    return np.where(np.isnan(a) | np.isnan(b), np.nan, ok.astype(float))",
    "",
    "",
    "def both(p, q, a, b):",
    "    return cmp(p & q, a, b)",
    "",
    "",
    "def either(p, q, a, b):",
    "    return cmp(p | q, a, b)",
    "",
]


def _operand(v: object, text: set[str]) -> str:  # noqa: ARG001
    if isinstance(v, int | float) and not isinstance(v, bool):
        return repr(float(v))
    return f"num({v!r})"


def _computed_lines(computed: list[dict], text: set[str]) -> list[str]:
    out = []
    for c in computed:
        op, name = c["op"], c["name"]
        a = _operand(c.get("a"), text)
        if op in UNARY_CODE:
            expr = UNARY_CODE[op].format(a=a)
        elif op == "where":
            b, cc = _operand(c.get("b"), text), _operand(c.get("c"), text)
            expr = f"np.where(np.isnan({a}), np.nan, np.where({a} != 0, {b}, {cc}))"
        elif op in COMPARE and (c.get("a") in text or c.get("b") in text):
            sides = [
                f"t[{x!r}].astype(str)" if x in text else repr(str(x)) for x in (c["a"], c["b"])
            ]
            expr = f"({sides[0]} {op} {sides[1]}).astype(float).to_numpy()"
        elif op in COMPARE:
            b = _operand(c.get("b"), text)
            expr = f"cmp({a} {op} {b}, {a}, {b})"
        else:
            expr = BINARY_CODE[op].format(a=a, b=_operand(c.get("b"), text))
        out.append(f"t[{name!r}] = np.broadcast_to({expr}, len(t)).astype(float)")
    return out


def _mask(f: dict, text: set[str]) -> str:
    kind = f.get("kind", "values" if "values" in f else "range")
    if kind == "missing":
        c = f["column"]
        return f"~is_missing({c!r}, t[{c!r}].to_numpy())"
    if kind == "region":
        xy = f"plotted({f['x']!r}, {f.get('y')!r})"
        pts = [[float(a), float(b)] for a, b in f["points"]]
        if f.get("shape") == "box":
            (x0, y0), (x1, y1) = pts[0], pts[1]
            x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
            return f"in_box({xy}, {x0!r}, {x1!r}, {y0!r}, {y1!r})"
        return f"in_lasso({xy}, {pts!r})"
    c = f["column"]
    if kind == "values":
        return f"t[{c!r}].astype(str).isin({[str(v) for v in f['values']]!r}).to_numpy()"
    parts = []
    if f.get("min") is not None:
        parts.append(f"(num({c!r}) >= {float(f['min'])!r})")
    if f.get("max") is not None:
        parts.append(f"(num({c!r}) <= {float(f['max'])!r})")
    return " & ".join(parts) or "np.ones(len(t), bool)"


def _region_helpers(sky: bool) -> list[str]:
    lines = [
        "def plotted(x, y):",
        '    """Plotted coordinates of a box or lasso (x = SKY: the dashboard\'s sky map)."""',
        '    if x == "SKY":',
        '        return mollweide(t["RA"].to_numpy(float), t["DEC"].to_numpy(float))',
        "    return t[x].to_numpy(float), (t[y].to_numpy(float) if y else np.zeros(len(t)))",
        "",
        "",
        "def in_box(xy, x0, x1, y0, y1):",
        "    xs, ys = xy",
        "    return (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)",
        "",
        "",
        "def in_lasso(xy, points):",
        "    from matplotlib.path import Path",
        "",
        "    xs, ys = xy",
        "    ok = np.isfinite(xs) & np.isfinite(ys)",
        "    out = np.zeros(len(xs), bool)",
        "    out[ok] = Path(np.array(points)).contains_points(np.column_stack([xs[ok], ys[ok]]))",
        "    return out",
        "",
    ]
    if sky:
        import inspect

        from .data import mollweide

        lines = [*inspect.getsource(mollweide).splitlines(), "", "", *lines]
    return lines


def view_code(dataset: Path, view: dict, text_columns: list[str] | None = None) -> str:
    """Python (pandas + matplotlib) that makes the same plot as a view.

    Parameters
    ----------
    dataset : Path
        The dataset folder.
    view : dict
        The view state: ``x`` (a column, or ``"SKY"``), ``y``, ``color``, ``filters`` (with their
        ``state``), ``computed`` columns.
    text_columns : list of str, optional
        The dataset's text columns (compared as text in computed columns).

    Returns
    -------
    str
        A runnable script.
    """
    x, y, color = view.get("x", "SKY"), view.get("y"), view.get("color") or "MODEL"
    filters = [f for f in view.get("filters") or [] if f.get("state", "on") != "off"]
    computed = view.get("computed") or []
    names = {c["name"] for c in computed}
    used = {x, y, color}
    for f in filters:
        used |= {f.get("column"), f.get("x"), f.get("y")}
    for c in computed:
        used |= {c.get(k) for k in "abc" if isinstance(c.get(k), str)}
    sky = x == "SKY" or any(f.get("x") == "SKY" for f in filters)
    cols = sorted(
        {c for c in used if isinstance(c, str) and c not in {"SKY", "MODEL", "GROUP"} | names}
        | ({"RA", "DEC"} if sky else set())
    )
    text = {"MODEL", "GROUP", *(text_columns or [])}
    uses_group = "GROUP" in used
    on = [f for f in filters if f.get("state", "on") == "on"]
    faded = [f for f in filters if f.get("state") == "faded"]
    regions = any(f.get("kind") == "region" for f in filters)
    lines = [
        "# Made by the elynx dashboard (copy as code). Needs elynx_data, pandas and matplotlib.",
        "import matplotlib.pyplot as plt",
        "import numpy as np",
        "",
        "from elynx_data.catalog import Catalog",
        "from elynx_data.missing import is_missing",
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
        "",
        *HELPERS,
        *(_region_helpers(sky) if regions else []),
        *(["# new columns made in the dashboard"] if computed else []),
        *_computed_lines(computed, text),
        "keep = np.ones(len(t), bool)",
        *(f"keep &= {_mask(f, text)}" for f in on),
        *(
            ["bright = np.ones(len(t), bool)  # objects that fail a faded filter are drawn grey"]
            + [f"bright &= {_mask(f, text)}" for f in faded]
            + ["dim = t[keep & ~bright]", "keep &= bright"]
            if faded
            else []
        ),
        "t = t[keep]",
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
        if faded:
            lines += [
                "ax.scatter(-np.radians(((dim['RA'] - 180) % 360) - 180), np.radians(dim['DEC']),",
                "           s=1, c='0.7', alpha=0.4)",
            ]
    else:
        lines += [
            "fig, ax = plt.subplots(figsize=(8, 6))",
            f"xs, ys = t[{x!r}], " + (f"t[{y!r}]" if y else "np.zeros(len(t))"),
            f"ax.set_xlabel({x!r})",
        ]
        if faded:
            lines.append(
                f"ax.scatter(dim[{x!r}], "
                + (f"dim[{y!r}]" if y else "np.zeros(len(dim))")
                + ", s=1, c='0.7', alpha=0.4)"
            )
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
