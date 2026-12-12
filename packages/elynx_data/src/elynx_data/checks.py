"""Checks of an export before training.

``shortcut_check``: whether the class can be guessed from things that should not matter.
``card_coverage``: whether the survey cards of test surveys stay inside what training showed.

Shortcut check
--------------

Uses only the length of each light curve, its time span, how many bands it has, and how many
points each survey has. A nearest-neighbour guesser is trained on the train split and scored
on the test split.

The score is the balanced accuracy: the share guessed right in each class, averaged over
classes, so always naming the most common class does not score well. Chance is
1 / number of classes. A score well above chance means a model could learn the class from
these shortcuts instead of from the light curve's shape.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from elynx_data.reader import ExportReader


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


def card_coverage(
    export_dir: str | Path,
    train_surveys: Iterable[str],
    test_surveys: Iterable[str],
    margin: float = 0.1,
) -> pd.DataFrame:
    """Card features of test surveys that lie outside what the training surveys showed.

    A model that reads survey cards (band features) can only be trusted on a new survey whose
    features look like those it was trained on. For each band feature and each test survey,
    this compares the test bands' values with the range of the training bands. For example,
    made-up survey set A has only symmetric filters, so the ``skew`` feature hardly changes in
    training, and real filters fall far outside it.

    Parameters
    ----------
    export_dir : str or Path
        An export with band features (``Prepare(band_features=[...])``).
    train_surveys : list of str
        Surveys seen in training.
    test_surveys : list of str
        Surveys to check.
    margin : float, default 0.1
        A value counts as outside if it is further than ``margin`` times the training range
        (at least 1e-6) beyond the lowest or highest training value.

    Returns
    -------
    pandas.DataFrame
        One row per feature and test survey: ``feature``, ``survey``, ``n_bands``,
        ``n_outside`` (test bands outside the training range), ``train_min``, ``train_max``,
        ``test_min``, ``test_max`` and ``distance`` (how far the furthest test band lies outside,
        in units of the training range; 0 if inside). Sorted with the worst rows first.

    Raises
    ------
    ValueError
        If the export has no band features, or a survey is not in the export.
    """
    folder = Path(export_dir)
    manifest = json.loads((folder / "manifest.json").read_text())
    bi = manifest.get("band_features")
    if not bi:
        raise ValueError(
            "the export has no band features (export with Prepare(band_features=[...]))"
        )
    from safetensors.numpy import load_file

    a = load_file(str(folder / bi["file"]))
    values, present, names = a["band_features"], a["band_features_mask"], list(bi["names"])
    band_survey = np.array([b["survey"] for b in manifest["bands"]])
    train, test = list(train_surveys), list(test_surveys)
    missing = sorted(set(train + test) - set(band_survey))
    if missing:
        raise ValueError(f"surveys {missing} are not in the export")
    in_train = np.isin(band_survey, train)
    rows = []
    for k, name in enumerate(names):
        tv = values[in_train & present[:, k], k]
        if len(tv) == 0:
            continue
        lo, hi = float(tv.min()), float(tv.max())
        slack = max(margin * (hi - lo), 1e-6)
        scale = max(hi - lo, 1e-6)
        for s in test:
            sel = (band_survey == s) & present[:, k]
            v = values[sel, k]
            if len(v) == 0:
                continue
            out = np.maximum(lo - v, v - hi)
            rows.append(
                {
                    "feature": name,
                    "survey": s,
                    "n_bands": len(v),
                    "n_outside": int((out > slack).sum()),
                    "train_min": lo,
                    "train_max": hi,
                    "test_min": float(v.min()),
                    "test_max": float(v.max()),
                    "distance": float(max(out.max(), 0.0) / scale),
                }
            )
    cols = ["feature", "survey", "n_bands", "n_outside", "train_min", "train_max"]
    cols += ["test_min", "test_max", "distance"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["n_outside", "distance"], ascending=False, kind="stable").reset_index(
        drop=True
    )


def card_coverage_warning(
    export_dir: str | Path, train_surveys: Iterable[str], test_surveys: Iterable[str]
) -> str | None:
    """A short message about test-survey card features outside the training range.

    Parameters
    ----------
    export_dir : str or Path
        An export.
    train_surveys : list of str
        Surveys seen in training.
    test_surveys : list of str
        Surveys to check.

    Returns
    -------
    str or None
        None if every test band is inside the training range, or the export has no band
        features.
    """
    manifest = json.loads((Path(export_dir) / "manifest.json").read_text())
    if not manifest.get("band_features"):
        return None
    df = card_coverage(export_dir, train_surveys, test_surveys)
    bad = df[df["n_outside"] > 0]
    if bad.empty:
        return None
    parts = [
        f"{f} ({', '.join(sorted(g['survey']))})" for f, g in bad.groupby("feature", sort=True)
    ]
    return (
        "survey-card features of test surveys outside the training range: "
        + "; ".join(parts)
        + ". A model may not carry over to these surveys; see elynx_data.checks.card_coverage."
    )
