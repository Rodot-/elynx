"""Shortcut check: whether the class can be guessed from things that should not matter.

Uses only the length of each light curve, its time span, how many bands it has, and how many
points each survey has. A nearest-neighbour guesser is trained on the train split and scored
on the test split.

The score is the balanced accuracy: the share guessed right in each class, averaged over
classes, so always naming the most common class does not score well. Chance is
1 / number of classes. A score well above chance means a model could learn the class from
these shortcuts instead of from the light curve's shape.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from elynx_data.reader import ExportReader

if TYPE_CHECKING:
    from pathlib import Path


def _shortcut_features(reader: ExportReader, limit: int | None, seed: int):
    n = len(reader)
    idx = (
        np.arange(n)
        if limit is None or n <= limit
        else np.sort(np.random.default_rng(seed).choice(n, limit, False))
    )
    bands = reader.manifest["bands"]
    surveys = sorted({b["survey"] for b in bands})
    band_survey = np.array([surveys.index(b["survey"]) for b in bands])
    rows, labels = [], []
    for i in idx:
        o = reader[int(i)]
        t = o["points"]["time"]
        f = [len(t), float(t.max() - t.min()) if len(t) else 0.0]
        if "band" in o["points"]:
            b = o["points"]["band"].astype(int)
            f.append(len(np.unique(b)))
            f += list(np.bincount(band_survey[b], minlength=len(surveys)))
        rows.append(f)
        labels.append(int(o["targets"]["class"]))
    names = ["points", "span_days"] + (
        ["bands"] + [f"points_{s}" for s in surveys] if "band" in reader[0]["points"] else []
    )
    return np.array(rows, float), np.array(labels), names


def _knn_score(xtr, ytr, xte, yte, k: int = 25) -> float:
    """Balanced accuracy of a k-nearest-neighbour vote.

    Features are rank-scaled; votes are weighted by 1 / class size, so big classes do not win
    every vote.
    """
    allx = np.vstack([xtr, xte])
    ranks = np.argsort(np.argsort(allx, axis=0, kind="stable"), axis=0) / max(len(allx) - 1, 1)
    rtr, rte = ranks[: len(xtr)], ranks[len(xtr) :]
    n_cls = int(max(ytr.max(), yte.max())) + 1
    w = 1.0 / np.maximum(np.bincount(ytr, minlength=n_cls), 1)
    pred = np.empty(len(rte), int)
    for a in range(0, len(rte), 2000):
        d = ((rte[a : a + 2000, None, :] - rtr[None, :, :]) ** 2).sum(-1)
        nn = np.argpartition(d, min(k, len(rtr) - 1), axis=1)[:, :k]
        pred[a : a + 2000] = [
            np.argmax(np.bincount(r, weights=w[r], minlength=n_cls)) for r in ytr[nn]
        ]
    recall = [np.mean(pred[yte == c] == c) for c in np.unique(yte)]
    return float(np.mean(recall))


def shortcut_check(export_dir: str | Path, limit: int = 20000, seed: int = 0) -> dict:
    """Scores for guessing the class from shortcuts, next to the chance level.

    Parameters
    ----------
    export_dir : str or Path
        An export with a class target.
    limit : int, default 20000
        Use at most this many training objects, and a quarter as many test objects (a random
        choice).
    seed : int, default 0
        Seed for that choice.

    Returns
    -------
    dict
        ``chance`` (1 / number of classes), ``n_train``, ``n_test``, and the balanced accuracy for
        each set of shortcuts (``length``, ``span``, ``length+span``, and with bands
        ``bands+surveys`` and ``all``).

    Raises
    ------
    ValueError
        If train or test is empty, or there is no class target.
    """
    tr, te = ExportReader(export_dir, "train"), ExportReader(export_dir, "test")
    if len(tr) == 0 or len(te) == 0:
        raise ValueError("the export needs objects in train and test")
    if "class" not in tr.manifest["targets"]:
        raise ValueError("the export has no class target")
    xtr, ytr, names = _shortcut_features(tr, limit, seed)
    xte, yte, _ = _shortcut_features(te, limit // 4, seed + 1)
    out = {"chance": 1.0 / len(np.unique(yte)), "n_train": len(ytr), "n_test": len(yte)}
    groups = {"length": [0], "span": [1], "length+span": [0, 1]}
    if len(names) > 2:
        groups["bands+surveys"] = list(range(2, len(names)))
        groups["all"] = list(range(len(names)))
    for g, cols in groups.items():
        out[g] = _knn_score(xtr[:, cols], ytr, xte[:, cols], yte)
    return out
