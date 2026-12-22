"""Extra numbers the benchmarks store for the dashboard's views (issue #148, part 2).

- :func:`confusion_rows`: true class x predicted class counts, one row per non-empty cell.
- :func:`roc_rows`: a binned ROC curve (about ``points`` points), so ``results.json`` stays small.
- :class:`Predictions`: one row per test object (where it came from, true and predicted class, top
  probability), written to ``predictions.parquet`` next to ``results.json``.

Each row carries the test's usual labels (window, level, model, run, ...) so a view can pick one
setting, the same way it picks rows of the other tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def confusion_rows(y_true: Any, y_pred: Any, labels: dict[str, Any]) -> list[dict]:
    """Counts of each (true class, predicted class) pair.

    Parameters
    ----------
    y_true, y_pred : array-like of str
    labels : dict
        Columns added to every row (the setting: window, level, model, ...).

    Returns
    -------
    list of dict
        ``{**labels, "true", "pred", "n"}``, non-empty cells only.
    """
    t = pd.DataFrame(
        {"true": np.asarray(y_true).astype(str), "pred": np.asarray(y_pred).astype(str)}
    )
    n = t.groupby(["true", "pred"], sort=True).size().reset_index(name="n")
    return [{**labels, "true": str(a), "pred": str(b), "n": int(v)}
            for a, b, v in n.itertuples(index=False)]  # fmt: skip


def roc_rows(positive: Any, score: Any, labels: dict[str, Any], points: int = 100) -> list[dict]:
    """A binned ROC curve: false and true positive rates at about ``points`` thresholds.

    Thresholds are quantiles of the scores, so the curve has its points where the objects are.

    Parameters
    ----------
    positive : array-like of bool
        True for the positive class (for example "unknown", or one class against the rest).
    score : array-like of float
        Higher = more likely positive.
    labels : dict
        Columns added to every row.
    points : int, optional

    Returns
    -------
    list of dict
        ``{**labels, "fpr", "tpr", "threshold", "auc"}`` from (0, 0) to (1, 1) (the two end
        points have no threshold: None); empty when only one class is present.
    """
    from sklearn.metrics import roc_auc_score

    pos = np.asarray(positive, bool)
    s = np.asarray(score, float)
    ok = np.isfinite(s)
    pos, s = pos[ok], s[ok]
    if pos.all() or not pos.any():
        return []
    auc = float(roc_auc_score(pos, s))
    thr = np.unique(np.quantile(s, np.linspace(0, 1, points)))[::-1]
    npos, nneg = pos.sum(), (~pos).sum()
    tpr = [(s[pos] >= t).sum() / npos for t in thr]
    fpr = [(s[~pos] >= t).sum() / nneg for t in thr]
    rows = [{**labels, "fpr": 0.0, "tpr": 0.0, "threshold": None, "auc": auc}]
    rows += [{**labels, "fpr": float(f), "tpr": float(p), "threshold": float(t), "auc": auc}
             for f, p, t in zip(fpr, tpr, thr, strict=True)]  # fmt: skip
    if rows[-1]["fpr"] < 1 or rows[-1]["tpr"] < 1:
        rows.append({**labels, "fpr": 1.0, "tpr": 1.0, "threshold": None, "auc": auc})
    return rows


class Predictions:
    """Collects one row per test object, and writes them to ``predictions.parquet``.

    Parameters
    ----------
    folder : Path
        The test's report folder.
    """

    def __init__(self, folder: Path):
        self.path = Path(folder) / "predictions.parquet"
        self.parts: list[pd.DataFrame] = []

    def add(
        self, labels: dict[str, Any], ids: pd.DataFrame, y_true: Any, y_pred: Any,
        p_max: Any = None,
    ) -> None:  # fmt: skip
        """Add the test objects of one setting.

        Parameters
        ----------
        labels : dict
            The setting (window, level, model, run, ...), one value each.
        ids : DataFrame
            ``DATASET``, ``MODEL`` and ``SNID`` of each test object (other columns are ignored).
        y_true, y_pred : array-like of str
        p_max : array-like of float, optional
            The predicted class's probability.
        """
        d = pd.DataFrame({c: ids[c].astype(str).to_numpy() for c in ("DATASET", "MODEL", "SNID")
                          if c in ids})  # fmt: skip
        d["true"] = np.asarray(y_true).astype(str)
        d["pred"] = np.asarray(y_pred).astype(str)
        if p_max is not None:
            d["p_max"] = np.asarray(p_max, float).astype("float32")
        for k, v in labels.items():
            d.insert(0, k, str(v))
        self.parts.append(d)

    def write(self) -> Path | None:
        """Write the file (string columns as categories, to keep it small).

        Returns
        -------
        Path or None
            The file, or None when nothing was added.
        """
        if not self.parts:
            return None
        df = pd.concat(self.parts, ignore_index=True)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype("category")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self.path, index=False)
        return self.path
