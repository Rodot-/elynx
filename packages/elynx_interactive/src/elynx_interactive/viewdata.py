"""Explorer views on the server: computed columns, filters and missing values (#154).

A view (the explorer's state) can hold:

- ``computed``: new columns made from others, ``{"name", "op", "a", "b", "c"}``. ``a``, ``b`` and
  ``c`` are column names (HEAD or earlier computed ones) or numbers. They are evaluated here with
  numpy, never with ``eval``.
- ``filters``: each has a ``state``: ``"on"`` (objects that fail are hidden), ``"faded"`` (they are
  drawn faded) or ``"off"`` (ignored). Kinds:

  - ``{"column", "min", "max"}`` for numbers, ``{"column", "values"}`` for text;
  - ``{"kind": "missing", "column"}``: drops the column's missing values (NaN, and fillers such as
    -999 from :mod:`elynx_data.missing`);
  - ``{"kind": "region", "shape": "box" | "lasso", "x", "y", "points"}``: keeps objects inside a
    box or lasso drawn on the plot of ``x`` against ``y`` (``x = "SKY"``: the sky map), in the
    plotted coordinates.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from elynx_data.missing import fillers, is_missing

UNARY: dict[str, tuple[str, Any]] = {
    "log10": ("log10(a)", lambda a: np.log10(np.where(a > 0, a, np.nan))),
    "ln": ("ln(a)", lambda a: np.log(np.where(a > 0, a, np.nan))),
    "sqrt": ("sqrt(a)", lambda a: np.sqrt(np.where(a >= 0, a, np.nan))),
    "abs": ("|a|", np.abs),
    "neg": ("-a", np.negative),
    "pow10": ("10^a", lambda a: np.power(10.0, a)),
}
BINARY: dict[str, tuple[str, Any]] = {
    "+": ("a + b", np.add),
    "-": ("a - b", np.subtract),
    "*": ("a × b", np.multiply),
    "/": ("a / b", lambda a, b: np.divide(a, np.where(b == 0, np.nan, b))),
    "**": ("a ^ b", np.power),
    "min": ("min(a, b)", np.fmin),
    "max": ("max(a, b)", np.fmax),
    ">": ("a > b", np.greater),
    ">=": ("a ≥ b", np.greater_equal),
    "<": ("a < b", np.less),
    "<=": ("a ≤ b", np.less_equal),
    "==": ("a = b", np.equal),
    "!=": ("a ≠ b", np.not_equal),
    "and": ("a and b", lambda a, b: (a != 0) & (b != 0)),
    "or": ("a or b", lambda a, b: (a != 0) | (b != 0)),
}
TERNARY: dict[str, tuple[str, Any]] = {"where": ("if a then b else c", None)}
COMPARE = {">", ">=", "<", "<=", "==", "!="}
STATES = ("on", "faded", "off")
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,39}$")
MAX_COMPUTED = 30


def operators() -> list[dict]:
    """The operators for the page's builder: key, how it reads and how many operands it takes."""
    return [
        {"op": k, "text": t, "args": n}
        for n, table in ((1, UNARY), (2, BINARY), (3, TERNARY))
        for k, (t, _) in table.items()
    ]


def describe(c: dict) -> str:
    """A computed column in words, for example ``MAG_g - MAG_r``."""
    table = {**UNARY, **BINARY, **TERNARY}
    text = table[c["op"]][0]
    return (
        text.replace("a", "\0a").replace("b", "\0b").replace("c", "\0c")
        .replace("\0a", str(c.get("a"))).replace("\0b", str(c.get("b")))
        .replace("\0c", str(c.get("c")))
    )  # fmt: skip


class View:
    """Columns (including computed ones) and filter masks for one explorer view of a dataset."""

    def __init__(self, ds: Any, view: dict | None = None):
        self.ds = ds
        view = view or {}
        self.computed: dict[str, dict] = {}
        types = {c["name"]: c["type"] for c in ds.columns()}
        known = set(types)
        self.text_columns = {n for n, t in types.items() if t == "text"}
        self.ds_names = known
        specs = view.get("computed") or []
        if len(specs) > MAX_COMPUTED:
            raise ValueError(f"at most {MAX_COMPUTED} computed columns")
        for c in specs:
            name = str(c.get("name", ""))
            if not NAME.match(name):
                raise ValueError(f"computed column name {name!r}: letters, digits and _ only")
            if name in known or name in self.computed or name == "SKY":
                raise ValueError(f"computed column name {name!r} is already a column")
            op = c.get("op")
            n = 1 if op in UNARY else 2 if op in BINARY else 3 if op in TERNARY else 0
            if not n:
                raise ValueError(f"{name}: unknown operator {op!r}")
            for key in "abc"[:n]:
                v = c.get(key)
                if (key == "b" and op in ("==", "!=") and isinstance(v, str)
                        and c.get("a") in self.text_columns):  # fmt: skip
                    continue  # MODEL == "TDE": a text value
                if (
                    isinstance(v, bool)
                    or v is None
                    or not (isinstance(v, int | float) or v in known or v in self.computed)
                ):
                    raise ValueError(f"{name}: {key} must be a number or an earlier column")
            self.computed[name] = c
        self.filters = view.get("filters") or []
        for f in self.filters:
            if f.get("state", "on") not in STATES:
                raise ValueError(f"filter state must be one of {STATES}")
        self._cache: dict[str, np.ndarray] = {}

    def columns(self) -> list[dict]:
        """The computed columns, described like HEAD columns (for the page's menus)."""
        return [
            {"name": n, "type": "number", "label": n, "unit": "", "computed": describe(c),
             "missing": []}
            for n, c in self.computed.items()
        ]  # fmt: skip

    def column(self, name: str) -> np.ndarray:
        """A column for every object: HEAD columns as stored, computed ones evaluated."""
        if name not in self.computed:
            return self.ds.column(name)
        if name not in self._cache:
            self._cache[name] = self._evaluate(self.computed[name])
        return self._cache[name]

    def numeric(self, name: str) -> np.ndarray:
        """A column as floats, with its missing values (fillers too) as NaN."""
        if name in self.computed:
            return self.column(name)
        col = self.ds.column(name)
        if col.dtype == object:
            return np.full(len(col), np.nan)
        v = col.astype(float)
        return np.where(is_missing(name, v), np.nan, v)

    def _operand(self, v: Any) -> np.ndarray | float:
        return float(v) if isinstance(v, int | float) else self.numeric(v)

    def _evaluate(self, c: dict) -> np.ndarray:
        n = len(self.ds.column("SNID"))
        op = c["op"]
        with np.errstate(all="ignore"):
            if op in UNARY:
                out = UNARY[op][1](np.broadcast_to(self._operand(c["a"]), n).astype(float))
            elif op == "where":
                cond = np.broadcast_to(self._operand(c["a"]), n)
                b = np.broadcast_to(self._operand(c["b"]), n)
                out = np.where(
                    np.isnan(cond), np.nan, np.where(cond != 0, b, self._operand(c["c"]))
                )
            elif op in COMPARE and any(self._is_text(c[k]) for k in "ab"):
                ta, tb = (self._text(c[k]) for k in "ab")
                out = BINARY[op][1](ta, tb).astype(float)
            else:
                a = np.broadcast_to(self._operand(c["a"]), n)
                b = np.broadcast_to(self._operand(c["b"]), n)
                out = np.asarray(BINARY[op][1](a, b), dtype=float)
                if op in COMPARE or op in ("and", "or"):
                    out[np.isnan(a) | np.isnan(b)] = np.nan  # missing stays missing
        out = np.asarray(out, dtype=float)
        out[~np.isfinite(out)] = np.nan
        return out

    def _is_text(self, v: Any) -> bool:
        return isinstance(v, str) and v in self.text_columns

    def _text(self, v: Any) -> np.ndarray | str:
        if self._is_text(v):
            return self.ds.column(v).astype(str)
        if isinstance(v, str) and v not in self.computed and v not in self.ds_names:
            return v  # a text value
        return str(v) if isinstance(v, int | float) else self.numeric(v).astype(str)

    def plotted(self, x: str, y: str | None) -> tuple[np.ndarray, np.ndarray]:
        """The plotted coordinates: the sky map's (Mollweide) or the columns as floats."""
        from .data import mollweide

        if x == "SKY":
            return mollweide(self.ds.column("RA"), self.ds.column("DEC"))
        xs = self.column(x).astype(float)
        ys = self.column(y).astype(float) if y else np.zeros(len(xs))
        return xs, ys

    def mask(self, state: str = "on") -> np.ndarray:
        """Objects that pass every filter in this state (``"on"`` or ``"faded"``)."""
        n = len(self.ds.column("SNID"))
        keep = np.ones(n, bool)
        for f in self.filters:
            if f.get("state", "on") == state:
                keep &= self.passes(f)
        return keep

    def passes(self, f: dict) -> np.ndarray:
        """Which objects pass one filter (its state is ignored here)."""
        kind = f.get("kind", "values" if "values" in f else "range")
        if kind == "missing":
            c = f["column"]
            if c in self.computed:
                return np.isfinite(self.column(c))
            col = self.ds.column(c)
            return ~is_missing(c, col if col.dtype == object else col.astype(float))
        if kind == "region":
            xs, ys = self.plotted(f["x"], f.get("y"))
            pts = np.asarray(f["points"], dtype=float)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
                raise ValueError("a region needs [x, y] points")
            if f.get("shape") == "box":
                (x0, x1), (y0, y1) = np.sort(pts[:2, 0]), np.sort(pts[:2, 1])
                return (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
            from matplotlib.path import Path

            ok = np.isfinite(xs) & np.isfinite(ys)
            inside = np.zeros(len(xs), bool)
            inside[ok] = Path(pts).contains_points(np.column_stack([xs[ok], ys[ok]]))
            return inside
        col = self.column(f["column"])
        if kind == "values":
            return np.isin(col.astype(str), [str(v) for v in f["values"]])
        v = col.astype(float) if f["column"] in self.computed else self.numeric(f["column"])
        keep = np.ones(len(v), bool)
        if f.get("min") is not None:
            keep &= v >= float(f["min"])
        if f.get("max") is not None:
            keep &= v <= float(f["max"])
        return keep


def column_fillers(name: str) -> list[float]:
    """The filler values that mean "missing" in a HEAD column (NaN always does too)."""
    return [float(v) for v in fillers(name)]
