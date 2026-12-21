"""Write a benchmark report: Markdown, figures, and every number as JSON, with provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .progress import _event


def dataset_fingerprint(folder: str | Path) -> dict:
    """Name and SHA-256 of a dataset's ``A_DATASET.json`` (identifies the exact dataset).

    Parameters
    ----------
    folder : str or Path

    Returns
    -------
    dict
        ``folder``, ``genversion`` and ``sha256`` (None if the file is missing).
    """
    meta = Path(folder) / "A_DATASET.json"
    if not meta.exists():
        return {"folder": str(folder), "genversion": None, "sha256": None}
    raw = meta.read_bytes()
    return {
        "folder": str(folder),
        "genversion": json.loads(raw).get("genversion"),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def git_commit() -> str | None:
    """The git commit of the elynx_data code, or None outside a git checkout.

    Returns
    -------
    str or None
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None


class Report:
    """Collect sections, tables, figures and numbers, then write them to a folder.

    Parameters
    ----------
    folder : str or Path
        Output folder (created): ``report.md``, ``results.json`` and ``figures/``.
    title : str
    cfg : dict, optional
        Run settings, stored with the results; the train and test dataset folders are
        fingerprinted.
    """

    def __init__(self, folder: str | Path, title: str, cfg: dict | None = None):
        self.folder = Path(folder)
        self.title = title
        self.cfg = cfg or {}
        self.lines: list[str] = []
        self.numbers: dict[str, Any] = {}

    def section(self, title: str, text: str = "") -> None:
        """Add a heading and optional text.

        Parameters
        ----------
        title, text : str
        """
        self.lines += ["", f"## {title}", ""] + ([text, ""] if text else [])

    def table(self, df: pd.DataFrame, floatfmt: str = ".3g") -> None:
        """Add a table (Markdown).

        Parameters
        ----------
        df : DataFrame
        floatfmt : str, default ".3g"
        """
        cols = [str(c) for c in df.columns]
        rows = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |"]
        rows.append("|" + "---|" * (len(cols) + 1))
        for idx, r in df.iterrows():
            cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
            rows.append("| " + " | ".join([str(idx)] + cells) + " |")
        self.lines += rows + [""]

    def figure(self, fig: Any, name: str, caption: str = "") -> None:
        """Save a matplotlib figure and link it.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
        name : str
            File name without extension (saved as PNG).
        caption : str
        """
        figdir = self.folder / "figures"
        figdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figdir / f"{name}.png", dpi=150, bbox_inches="tight")
        self.lines += [f"![{caption or name}](figures/{name}.png)", ""]
        if caption:
            self.lines += [f"*{caption}*", ""]

    def add_numbers(self, key: str, value: Any) -> None:
        """Store numbers (anything JSON can hold) under a key in ``results.json``.

        Parameters
        ----------
        key : str
        value : Any
        """
        self.numbers[key] = value

    def write(self) -> Path:
        """Write ``report.md`` and ``results.json``.

        Returns
        -------
        Path
            The report file.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        datasets: dict[str, dict] = {}
        if "train" in self.cfg:
            datasets["train"] = dataset_fingerprint(self.cfg["train"])
        for k, v in (self.cfg.get("tests") or {}).items():
            if isinstance(v, str):
                datasets[k] = dataset_fingerprint(v)
        prov = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git": git_commit(),
            "config": self.cfg,
            "datasets": datasets,
        }
        head = [f"# {self.title}", "", f"Created {prov['created']}, code {prov['git']}."]
        for k, d in datasets.items():
            sha = (d["sha256"] or "none")[:12]
            head.append(f"- {k}: {d['genversion']} (`{d['folder']}`, A_DATASET.json {sha})")
        path = self.folder / "report.md"
        path.write_text("\n".join(head + self.lines) + "\n")
        (self.folder / "results.json").write_text(
            json.dumps({"provenance": prov, "results": self.numbers}, indent=1, default=str)
        )
        # the run's record links to the results (elynx runs, the dashboard's Runs page)
        _event("results", folder=str(self.folder), message=f"results written: {self.title}")
        return path
