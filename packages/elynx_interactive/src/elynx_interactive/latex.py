"""LaTeX exports for papers: tables, macros, figures and a .bib, in a journal's style (#144).

The dashboard's *Export for a paper* button and ``elynx export-latex VIEW.json`` use the same
code. An export is a folder with the snippets (``*.tex``), figures (PDF), ``references.bib``, a
``preview.tex`` that puts them in a document of the chosen style, ``view.json`` (what to rerun)
and a ``README.md``. Every number comes from the dataset or ``results.json``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Journal styles: the class files to look for (first found is used) and how to get them.
STYLES: dict[str, dict[str, Any]] = {
    "aastex": {
        "title": "AASTeX (ApJ, AJ, ApJS)",
        "classes": ["aastex7", "aastex631"],
        "install": "AASTeX 6.31 is in the TeX Live package texlive-publishers; AASTeX 7 from "
        "https://journals.aas.org/aastexguide/",
        "width": {"single": 3.4, "double": 7.1},
        "bst": ["aasjournalv7", "aasjournal"],
    },
    "mnras": {
        "title": "MNRAS",
        "classes": ["mnras"],
        "install": "TeX Live package texlive-publishers",
        "width": {"single": 3.3, "double": 7.0},
        "bst": ["mnras"],
    },
    "aa": {
        "title": "A&A",
        "classes": ["aa"],
        "install": "the A&A author kit, https://www.aanda.org/for-authors (not in TeX Live)",
        "width": {"single": 3.5, "double": 7.2},
        "bst": ["aa"],
    },
    "plain": {
        "title": "Plain LaTeX (article)",
        "classes": ["article"],
        "install": "any LaTeX",
        "width": {"single": 3.4, "double": 6.5},
        "bst": ["plainnat"],
    },
}
SIUNITX_INSTALL = "TeX Live package texlive-science"

# what each export kind needs and makes (the page lists these)
KINDS: dict[str, str] = {
    "dataset": "Tables of the classes (objects, redshifts, models) and surveys of a dataset",
    "columns": "A table of chosen columns for chosen objects",
    "figure": "The explorer's plot as a PDF figure",
    "object": "One object's light curves as a figure, with a table of its values",
    "bench": "A benchmark result table and a macro for every number in it",
    "runfile": "A table of the simulation settings that differ from the defaults",
}


def _kpsewhich(name: str) -> bool:
    exe = shutil.which("kpsewhich")
    if not exe:
        return False
    r = subprocess.run([exe, name], capture_output=True, text=True, timeout=30)
    return r.returncode == 0 and bool(r.stdout.strip())


def styles() -> dict[str, dict[str, Any]]:
    """Each style with ``available`` and the class found (or what to install); plus siunitx."""
    out: dict[str, dict[str, Any]] = {}
    for key, st in STYLES.items():
        found = next((c for c in st["classes"] if _kpsewhich(c + ".cls")), None)
        bst = next((b for b in st["bst"] if _kpsewhich(b + ".bst")), st["bst"][-1])
        out[key] = {
            "title": st["title"],
            "available": found is not None,
            "class": found,
            "bst": bst,
            "install": st["install"],
        }
    out["siunitx"] = {
        "title": "siunitx (units)",
        "available": _kpsewhich("siunitx.sty"),
        "class": None,
        "install": SIUNITX_INSTALL,
    }
    return out


# ---------------------------------------------------------------------------- formatting
_TEX_ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
            "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}  # fmt: skip


def tex(s: Any) -> str:
    """Escape text for LaTeX."""
    s = str(s).replace("\\", r"\textbackslash{}")
    return "".join(_TEX_ESC.get(ch, ch) for ch in s)


def fmt(v: Any, sig: int = 3) -> str:
    """A number with ``sig`` significant figures (integers stay whole), as text."""
    if v is None:
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}".replace(",", "{,}")
    if isinstance(v, float):
        if v != v:  # NaN
            return "--"
        if v == int(v) and abs(v) < 1e6:
            return str(int(v))
        t = f"{v:#.{sig}g}"  # keep trailing zeros: 0.200
        return t.rstrip(".") if "e" not in t else t
    return tex(v)


_DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()


def macro_name(*parts: Any, prefix: str = "elynx") -> str:
    """A LaTeX macro name from labels (letters only: digits become words)."""
    out = prefix
    for p in parts:
        words = re.split(r"[^0-9A-Za-z]+", str(p))
        for w in words:
            if not w:
                continue
            w = "".join(_DIGITS[int(c)] if c.isdigit() else c for c in w)
            out += w[0].upper() + w[1:]
    return out


# units of HEAD columns: (siunitx, plain LaTeX)
UNITS = {
    "RA": (r"\degree", r"deg"), "DEC": (r"\degree", r"deg"), "PEAKMJD": (r"\day", "d"),
    "MJD_TRIGGER": (r"\day", "d"), "MWEBV": (r"mag", "mag"),
    "HOSTGAL_LOGMASS": ("", r"$\log M_\odot$"),
    "HOSTGAL_SNSEP": (r"\arcsecond", "arcsec"), "SIM_DLMU": (r"mag", "mag"),
    "HOSTGAL_MAG_r": (r"mag", "mag"), "SIM_PEAKMAG_r": (r"mag", "mag"),
}  # fmt: skip


def unit(column: str, use_siunitx: bool) -> str:
    """A column's unit as LaTeX (empty when unknown or unitless)."""
    si, plain = UNITS.get(column, ("", ""))
    if use_siunitx and si:
        return rf"\si{{{si}}}"
    return plain


def table(
    style: str,
    columns: list[str],
    rows: list[list[Any]],
    caption: str,
    label: str,
    notes: str = "",
    align: str | None = None,
    wide: bool = False,
) -> str:
    r"""A table in a journal's style: ``deluxetable`` for AASTeX, ``table`` + booktabs otherwise.

    ``columns`` are already LaTeX; cells are formatted with :func:`fmt` unless they are ``str``
    starting with ``\raw`` (then used as they are, without the marker).
    """
    align = align or ("l" + "c" * (len(columns) - 1))

    def cell(v: Any) -> str:
        if isinstance(v, str) and v.startswith("\\raw"):
            return v[4:]
        return fmt(v)

    body = [" & ".join(cell(v) for v in r) for r in rows]
    if style == "aastex":
        env = "deluxetable*" if wide else "deluxetable"
        lines = [
            rf"\begin{{{env}}}{{{align}}}",
            rf"\tablecaption{{{caption}\label{{{label}}}}}",
            r"\tablehead{" + " & ".join(rf"\colhead{{{c}}}" for c in columns) + "}",
            r"\startdata",
            " \\\\\n".join(body),
            r"\enddata",
        ]
        if notes:
            lines.append(rf"\tablecomments{{{notes}}}")
        lines.append(rf"\end{{{env}}}")
    else:
        env = "table*" if wide else "table"
        lines = [
            rf"\begin{{{env}}}",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{align}}}",
            r"\toprule",
            " & ".join(columns) + r" \\",
            r"\midrule",
            *[b + r" \\" for b in body],
            r"\bottomrule",
            r"\end{tabular}",
        ]
        if notes:
            lines.append(rf"\par\smallskip{{\footnotesize {notes}}}")
        lines.append(rf"\end{{{env}}}")
    return "\n".join(lines) + "\n"


def figure_block(style: str, pdf: str, caption: str, label: str, wide: bool = False) -> str:
    """A ``figure`` block for a PDF made by the export."""
    env = "figure*" if wide else "figure"
    width = r"\textwidth" if wide else r"\columnwidth"
    return "\n".join([
        rf"\begin{{{env}}}",
        r"\centering",
        rf"\includegraphics[width={width}]{{{pdf}}}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\end{{{env}}}",
    ]) + "\n"  # fmt: skip


# journal abbreviations that ADS BibTeX uses; AASTeX defines them, other classes may not
JOURNALS = {
    "apj": "ApJ", "apjl": "ApJL", "apjs": "ApJS", "aj": "AJ", "mnras": "MNRAS", "aap": "A\\&A",
    "aaps": "A\\&AS", "pasp": "PASP", "pasa": "PASA", "araa": "ARA\\&A", "apss": "Ap\\&SS",
    "ssr": "SSRv", "prd": "PhRvD", "nat": "Nature", "jcap": "JCAP", "aplett": "Astrophys.~Lett.",
}  # fmt: skip


def journal_macros() -> str:
    r"""``\providecommand`` lines for the journal abbreviations, for any class."""
    return "\n".join(rf"\providecommand{{\{k}}}{{{v}}}" for k, v in JOURNALS.items()) + "\n"


def preview(style: str, inputs: list[str], use_siunitx: bool, bib: bool) -> str:
    """A small document of the style that puts the snippets together (to check they compile)."""
    st = styles()[style]
    cls = st["class"] or STYLES[style]["classes"][-1]
    # AASTeX loads natbib itself, MNRAS with its usenatbib option; the others need the package
    pkgs = ["graphicx"] + {"aastex": [], "mnras": ["booktabs"]}.get(style, ["booktabs", "natbib"])
    opts = "[usenatbib]" if style == "mnras" else ""
    lines = [
        rf"\documentclass{opts}{{{cls}}}",
        *[rf"\usepackage{{{p}}}" for p in pkgs],
        journal_macros().rstrip(),
        *(
            # AASTeX defines \tablenum too; siunitx needs the name free
            ([r"\let\tablenum\undefined"] if style == "aastex" else []) + [r"\usepackage{siunitx}"]
            if use_siunitx
            else []
        ),
        r"\begin{document}",
        *[rf"\input{{{i}}}" for i in inputs],
    ]
    if bib:
        lines += [
            r"\nocite{*}",
            rf"\bibliographystyle{{{st['bst']}}}",
            r"\bibliography{references}",
        ]
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- references
def _references_files() -> tuple[Path, Path]:
    from elynx import CONFIG_DIR

    docs = Path(CONFIG_DIR).parent / "docs"
    return docs / "references.bib", docs / "references.md"


def bib_entries() -> dict[str, str]:
    """Every entry of ``docs/references.bib`` by key (the key is the anchor in references.md)."""
    bib, _ = _references_files()
    if not bib.is_file():
        return {}
    text = bib.read_text()
    out = {}
    for m in re.finditer(r"(?ms)^@\w+\{([^,]+),.*?^\}\s*$", text):
        out[m.group(1).strip()] = m.group(0).strip()
    return out


def cited_by(names: list[str], page: str) -> list[str]:
    """Reference keys cited in the table rows of a docs page that start with one of ``names``."""
    _, md = _references_files()
    path = md.parent / page
    if not path.is_file():
        return []
    keys: list[str] = []
    for line in path.read_text().splitlines():
        cells = [c.strip().strip("`") for c in line.split("|")]
        if len(cells) > 2 and cells[1] in names:
            keys += re.findall(r"#ref-([\w-]+)", line) + re.findall(r"<ref-([\w-]+)>", line)
    return list(dict.fromkeys(keys))


CORE_REFS = ["dai2026"]  # LightCurveLynx, cited by every export


def bib_for(keys: list[str]) -> tuple[str, list[str]]:
    """A .bib with these keys (plus the core ones) and the keys not found."""
    entries = bib_entries()
    want = list(dict.fromkeys(CORE_REFS + keys))
    text = "\n\n".join(entries[k] for k in want if k in entries)
    return (text + "\n" if text else ""), [k for k in want if k not in entries]


def cite(keys: list[str]) -> str:
    r"""``\citep{a,b}`` for the found keys (empty when none)."""
    found = [k for k in keys if k in bib_entries()]
    return rf"\citep{{{','.join(found)}}}" if found else ""


# ---------------------------------------------------------------------------- exports
class Export:
    """Files made by one export, before they are written."""

    def __init__(self, kind: str, style: str, view: dict, siunitx: bool = False) -> None:
        self.kind, self.style, self.view, self.siunitx = kind, style, view, siunitx
        self.files: dict[str, str | bytes] = {}
        self.inputs: list[str] = []
        self.refs: list[str] = []
        self.notes: list[str] = []
        self.source: dict[str, Any] = {}

    def add_tex(self, name: str, text: str) -> None:
        """Add a snippet (with the header) that preview.tex inputs."""
        self.files[name] = self.header() + text
        self.inputs.append(name.removesuffix(".tex"))

    def header(self) -> str:
        """The comment at the top of each file: elynx version, source, remake command."""
        import elynx

        src = ", ".join(f"{k} {v}" for k, v in self.source.items() if v)
        return (
            f"% Made by elynx {elynx.__version__} (export-latex {self.kind}, style {self.style})"
            f" on {time.strftime('%Y-%m-%d')}.\n% From: {src or 'see view.json'}.\n"
            "% Remake: elynx export-latex view.json -o THIS_FOLDER\n"
        )


def _dataset(view: dict) -> Any:
    from .data import Dataset

    if not view.get("dataset"):
        raise ValueError("this export needs a dataset (view['dataset'])")
    return Dataset(view["dataset"])


def _fingerprint(ds: Any) -> str | None:
    fp = ds.meta.get("fingerprint")
    if isinstance(fp, dict):
        fp = fp.get("hash") or fp.get("short") or json.dumps(fp, sort_keys=True)[:12]
    return str(fp)[:12] if fp else None


def export_dataset(ex: Export) -> None:
    """Classes table (objects, median and 90% redshift range) and surveys table."""
    import numpy as np

    from .data import broad_groups

    ds = _dataset(ex.view)
    s = ds.summary()
    ex.source = {"dataset": s["name"], "fingerprint": _fingerprint(ds)}
    z = (
        np.asarray(ds.column("REDSHIFT_FINAL"), float)
        if "REDSHIFT_FINAL" in ds.head_schema
        else None
    )
    models = np.asarray(ds.column("MODEL")) if z is not None else None
    groups = broad_groups()
    rows = []
    for m, n in sorted(s["models"].items(), key=lambda kv: (groups.get(kv[0], ""), kv[0])):
        zz = z[models == m] if z is not None else np.array([])
        zz = zz[np.isfinite(zz)]
        zcell: Any = "--"
        if len(zz):
            lo, med, hi = np.percentile(zz, [5, 50, 95])
            zcell = f"\\raw{med:.2f} ({lo:.2f}--{hi:.2f})"
        refs = cited_by([m], "classes.md")
        ex.refs += refs
        rows.append([f"\\raw\\texttt{{{tex(m)}}}", groups.get(m, "--"), int(n), zcell,
                     "\\raw" + cite(refs)])  # fmt: skip
    ex.add_tex("classes.tex", table(
        ex.style,
        ["Class", "Broad class", "Objects", "Redshift", "Model"],
        rows,
        caption=f"Classes in {tex(s['name'])}: objects, and the median redshift with the "
        "range holding 90\\% of objects.",
        label="tab:classes",
        notes=f"{fmt(s['objects'])} objects in all.",
        align="llrcl",
    ))  # fmt: skip
    srows = []
    for sv in s["surveys"]:
        refs = cited_by([sv.upper(), sv], "surveys.md")
        ex.refs += refs
        srows.append([f"\\raw\\texttt{{{tex(sv)}}}", "\\raw" + cite(refs)])
    if s["made_up_surveys"]:
        srows.append([f"\\raw{len(s['made_up_surveys'])} made-up surveys", "--"])
    ex.add_tex("surveys.tex", table(
        ex.style, ["Survey", "Reference"], srows,
        caption=f"Surveys in {tex(s['name'])}.", label="tab:surveys", align="ll",
    ))  # fmt: skip


def export_columns(ex: Export) -> None:
    """Chosen HEAD columns for chosen objects (at most 200 rows)."""
    ds = _dataset(ex.view)
    ex.source = {"dataset": ds.name, "fingerprint": _fingerprint(ds)}
    cols = list(ex.view.get("columns") or ["SNID", "MODEL", "REDSHIFT_FINAL"])
    unknown = [c for c in cols if c not in ds.head_schema and c != "MODEL"]
    if unknown:
        raise ValueError(f"no such columns: {unknown}")
    snids = [str(x) for x in (ex.view.get("snids") or [])][:200]
    if not snids:
        raise ValueError("choose objects (view['snids'], at most 200)")
    rows = []
    for sn in snids:
        o = ds.object(sn)
        head = {**o["head"], "MODEL": o["model"]}
        rows.append([head.get(c) for c in cols])

    def heading(c: str) -> str:
        u = unit(c, ex.siunitx)
        return rf"\texttt{{{tex(c)}}}" + (f" ({u})" if u else "")

    ex.add_tex("objects.tex", table(
        ex.style, [heading(c) for c in cols], rows,
        caption=f"Objects from {tex(ds.name)}.", label="tab:objects",
        wide=len(cols) > 5,
    ))  # fmt: skip


# fonts sized for a journal column (figures are made at their printed width)
FONT = {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7}
FONT_RC = f"matplotlib.rcParams.update({FONT!r})\n"


def _run_plot(code: str, pdf: Path, width: float) -> None:
    code = code.replace("plt.show()", f"fig.set_size_inches({width}, {width * 0.62})\n"
                        f"fig.savefig({str(pdf)!r}, bbox_inches='tight')")  # fmt: skip
    code = "import matplotlib\nmatplotlib.use('Agg')\n" + FONT_RC + code
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not pdf.is_file():
        raise RuntimeError("the figure could not be made: " + r.stderr[-500:])


def export_figure(ex: Export, tmp: Path) -> None:
    """The explorer's plot (same as Copy as code), as a PDF and a figure block."""
    from .codegen import view_code

    ds = _dataset(ex.view)
    ex.source = {"dataset": ds.name, "fingerprint": _fingerprint(ds)}
    view = ex.view.get("view") or {}
    wide = ex.view.get("width") == "double"
    width = STYLES[ex.style]["width"]["double" if wide else "single"]
    pdf = tmp / "explorer.pdf"
    text = [c["name"] for c in ds.columns() if c["type"] == "text"]
    _run_plot(view_code(ds.path, view, text), pdf, width)
    ex.files["explorer.pdf"] = pdf.read_bytes()
    x, y = view.get("x", "SKY"), view.get("y")
    what = "Sky positions" if x == "SKY" else f"{tex(y or 'count')} against {tex(x)}"
    ex.add_tex("explorer_figure.tex", figure_block(
        ex.style, "explorer.pdf",
        f"{what} of objects in {tex(ds.name)}, coloured by {tex(view.get('color', 'GROUP'))}.",
        "fig:explorer", wide,
    ))  # fmt: skip


def export_object(ex: Export, tmp: Path) -> None:
    """One object's light curves (PDF) and a table of its main values."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(FONT)  # type: ignore[arg-type]
    ds = _dataset(ex.view)
    sn = str(ex.view.get("snid") or "")
    if not sn:
        raise ValueError("choose an object (view['snid'])")
    o = ds.object(sn)
    ex.source = {"dataset": ds.name, "object": sn, "fingerprint": _fingerprint(ds)}
    surveys = [s for s in o["light_curves"] if s not in o["made_up_surveys"]]
    wide = ex.view.get("width") == "double"
    width = STYLES[ex.style]["width"]["double" if wide else "single"]
    fig, axes = plt.subplots(len(surveys) or 1, 1, figsize=(width, 1.6 * max(1, len(surveys))),
                             sharex=True, squeeze=False)  # fmt: skip
    for ax, s in zip(axes[:, 0], surveys, strict=False):
        for b, d in sorted(o["light_curves"][s].items(),
                           key=lambda kv: o["bands"].get(s, {}).get(kv[0], 0)):  # fmt: skip
            ax.errorbar(d["mjd"], d["flux"], d["err"], fmt="o", ms=2, lw=0.6, label=b)
        ax.set_ylabel(f"{s}\nflux")
        ax.legend(fontsize=6, ncol=3, frameon=False)
    axes[-1, 0].set_xlabel("MJD")
    pdf = tmp / "object.pdf"
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    ex.files["object.pdf"] = pdf.read_bytes()
    h = {**o["head"], "MODEL": o["model"]}
    ex.add_tex("object_figure.tex", figure_block(
        ex.style, "object.pdf",
        f"Light curves of object {tex(sn)} ({tex(o['model'])}, "
        f"$z = {fmt(h.get('REDSHIFT_FINAL'))}$) in {tex(ds.name)}.", "fig:object", wide,
    ))  # fmt: skip
    keys = [k for k in ("MODEL", "REDSHIFT_FINAL", "RA", "DEC", "PEAKMJD", "MWEBV",
                        "HOSTGAL_LOGMASS", "HOSTGAL_SFR") if k in h]  # fmt: skip
    keys += [k for k in ex.view.get("columns") or [] if k in h and k not in keys]
    ex.add_tex("object_table.tex", table(
        ex.style, ["Value", "This object", "Unit"],
        [[f"\\raw\\texttt{{{tex(k)}}}", h[k], "\\raw" + unit(k, ex.siunitx)] for k in keys],
        caption=f"Values of object {tex(sn)}.", label="tab:object", align="lrl",
    ))  # fmt: skip


def export_bench(ex: Export, tmp: Path) -> None:
    """A benchmark table (as on the Benchmarks page) and one macro per number."""
    from . import bench

    folder = ex.view.get("benchmarks")
    test, tname = ex.view.get("test"), ex.view.get("table")
    if not (folder and test and tname):
        raise ValueError("needs view['benchmarks'], ['test'] and ['table']")
    bf = bench.BenchFolder(folder)
    v = ex.view.get("bench") or {}
    rows = bf.rows(test, tname)
    desc = bench.describe_table(rows)
    metric = v.get("metric") or desc["metrics"][0]
    names = [lab["name"] for lab in desc["labels"]]
    group = v.get("group") or (names[0] if names else None)
    color = v.get("color") if "color" in v else (names[1] if len(names) > 1 else None)
    fixed = v.get("fixed")
    if fixed is None:  # as the page does: every other label at its first value
        fixed = {
            n: desc["first"][n] for n in names if n not in (group, color) and n in desc["first"]
        }
    v = {**v, "group": group, "color": color}
    cells = bench.aggregate(rows, metric, group, color, fixed)
    ex.view = {**ex.view, "bench": {**v, "metric": metric, "fixed": fixed}}
    ex.source = {"benchmarks": Path(folder).name, "test": test, "table": tname}
    groups = list(dict.fromkeys(c["group"] for c in cells))
    colors = list(dict.fromkeys(c["color"] for c in cells))
    look = {(c["group"], c["color"]): c for c in cells}
    macros, seen = [], set()
    rows_tex = []
    for g in groups:
        r: list[Any] = [tex(g)]
        for c in colors:
            cell = look.get((g, c))
            if cell is None:
                r.append("--")
                continue
            name = macro_name(test, metric, g, c or "")
            while name in seen:
                name += "X"
            seen.add(name)
            val = fmt(cell["mean"])
            macros.append(rf"\newcommand{{\{name}}}{{{val}}}  % mean of {cell['n']} rows")
            text = rf"\{name}{{}}"
            if cell["n"] > 1:
                text += rf" [{fmt(cell['min'])}, {fmt(cell['max'])}]"
            r.append("\\raw" + text)
        rows_tex.append(["\\raw" + str(r[0])] + r[1:])
    ex.files["macros.tex"] = ex.header() + "\n".join(macros) + "\n"
    ex.inputs.insert(0, "macros")
    head = [tex(v.get("group") or "")] + [tex(c) if c else tex(metric) for c in colors]
    ex.add_tex("bench_table.tex", table(
        ex.style, head, rows_tex,
        caption=f"{tex(test)}: {tex(metric)} (mean; the lowest and highest over seeds in "
        "brackets).", label=f"tab:{test.lower()}",
        wide=len(colors) > 4,
    ))  # fmt: skip


def export_runfile(ex: Export) -> None:
    """The settings of a run file that differ from the defaults, with what each does."""
    import yaml

    from elynx import CONFIG_DIR, schema

    path = ex.view.get("run_file")
    if not path:
        raise ValueError("needs view['run_file']")
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    default = yaml.safe_load((Path(CONFIG_DIR) / "default.yaml").read_text()) or {}
    changes = schema.diff(default, {**default, **cfg})
    by_key = schema.by_key()
    rows = []
    for ch in changes:
        k = ch["key"]
        val = ch.get("new")
        text = json.dumps(val) if isinstance(val, (list, dict)) else val
        rows.append([f"\\raw\\texttt{{{tex(k)}}}", tex(text) if isinstance(text, str) else text,
                     tex(by_key.get(k, {}).get("help", ""))])  # fmt: skip
    ex.source = {"run file": Path(path).name}
    ex.add_tex("settings.tex", table(
        ex.style, ["Setting", "Value", "What it does"], rows,
        caption=f"Simulation settings of {tex(Path(path).stem)} that differ from the defaults.",
        label="tab:settings", align="llp{0.5\\textwidth}", wide=True,
    ))  # fmt: skip


EXPORTERS: dict[str, Callable[..., None]] = {
    "dataset": export_dataset,
    "columns": export_columns,
    "figure": export_figure,
    "object": export_object,
    "bench": export_bench,
    "runfile": export_runfile,
}
NEEDS_TMP = {"figure", "object", "bench"}


def make(view: dict, style: str = "aastex", siunitx: bool = False) -> Export:
    """Make an export in memory (nothing written).

    Parameters
    ----------
    view : dict
        ``kind`` (one of :data:`KINDS`) and what that kind needs (``dataset``, ``snid``,
        ``benchmarks``/``test``/``table``/``bench``, ``run_file``...).
    style : str
        One of :data:`STYLES`.
    siunitx : bool
        Write units with siunitx (only if it is installed).
    """
    import tempfile

    kind = view.get("kind")
    if kind not in EXPORTERS:
        raise ValueError(f"kind must be one of {sorted(EXPORTERS)}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {sorted(STYLES)}")
    use_si = siunitx and styles()["siunitx"]["available"]
    ex = Export(kind, style, view, use_si)
    with tempfile.TemporaryDirectory() as t:
        if kind in NEEDS_TMP:
            EXPORTERS[kind](ex, Path(t))
        else:
            EXPORTERS[kind](ex)
    bib, missing = bib_for(ex.refs)
    if bib:
        ex.files["references.bib"] = bib
    if missing:
        ex.notes.append("not in docs/references.bib: " + ", ".join(missing))
    st = styles()
    if siunitx and not use_si:
        ex.notes.append(f"siunitx not found: units written plainly (install {SIUNITX_INSTALL})")
    ex.files["preview.tex"] = preview(style, ex.inputs, use_si, bool(bib))
    if not st[style]["available"]:
        ex.notes.append(
            f"{STYLES[style]['title']} class not found ({', '.join(STYLES[style]['classes'])}"
            f".cls): install {STYLES[style]['install']} to compile preview.tex"
        )
    ex.files["view.json"] = json.dumps({**view, "style": style}, indent=1, default=str) + "\n"
    ex.files["README.md"] = readme(ex)
    return ex


def readme(ex: Export) -> str:
    """What is in the export folder and where it came from."""
    lines = [
        f"# elynx LaTeX export: {ex.kind} ({STYLES[ex.style]['title']})",
        "",
        KINDS[ex.kind] + ".",
        "",
        "From: " + (", ".join(f"{k} {v}" for k, v in ex.source.items() if v) or "see view.json"),
        "",
        "| File | What it is |",
        "|---|---|",
    ]
    for name in ex.files:
        what = {
            "macros.tex": "one \\newcommand per number; \\input it in the preamble",
            "preview.tex": "a small document of this style that puts everything together",
            "references.bib": "the references cited (from elynx's docs/references.bib)",
            "view.json": "what was exported; remake with `elynx export-latex view.json -o DIR`",
        }.get(name, "figure (PDF)" if name.endswith(".pdf") else "snippet to \\input")
        lines.append(f"| `{name}` | {what} |")
    lines.append("| `README.md` | this file |")
    if ex.notes:
        lines += ["", "Notes:", *[f"- {n}" for n in ex.notes]]
    return "\n".join(lines) + "\n"


def default_folder(name: str) -> Path:
    """``$ELYNX_OUTPUT_DIR/exports/latex/<name>``."""
    import elynx

    if not re.fullmatch(r"[\w.-]+", name):
        raise ValueError("use letters, digits, '.', '-' and '_' in the name")
    return Path(elynx.OUTPUT_DIR) / "exports" / "latex" / name


def write(ex: Export, folder: str | Path, overwrite: bool = False) -> Path:
    """Write an export's files into ``folder`` (refuses to replace files unless ``overwrite``)."""
    folder = Path(folder)
    clash = [n for n in ex.files if (folder / n).exists()]
    if clash and not overwrite:
        raise FileExistsError(f"{folder} already has {', '.join(clash)}")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in ex.files.items():
        p = folder / name
        if isinstance(data, bytes):
            p.write_bytes(data)
        else:
            p.write_text(data)
    return folder


def compile_preview(folder: str | Path) -> dict[str, Any]:
    """Build ``preview.tex`` with pdflatex (and bibtex); returns ``ok`` and the log's errors."""
    folder = Path(folder)
    exe = shutil.which("pdflatex")
    if not exe:
        return {"ok": False, "errors": ["pdflatex not found"]}
    cmd = [exe, "-interaction=nonstopmode", "-halt-on-error", "preview.tex"]
    r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=300)
    if (folder / "references.bib").exists() and shutil.which("bibtex"):
        subprocess.run(["bibtex", "preview"], cwd=folder, capture_output=True, timeout=120)
        r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=300)
        r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=300)
    errors = [ln for ln in r.stdout.splitlines() if ln.startswith("!")]
    return {"ok": r.returncode == 0 and (folder / "preview.pdf").is_file(), "errors": errors}
