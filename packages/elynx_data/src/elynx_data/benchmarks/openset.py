"""T9: unknown classes (open set).

ELAsTiCC has classes elynx doesn't simulate (AGN, variable stars, dwarf novae, flares,
microlensing: ``open_set`` in the class map). A classifier trained on elynx should flag them as
"not one of mine" rather than force them into a transient class. This test scores every ELAsTiCC
object of the shared classes ("known") and of the open-set classes ("unknown") with:

- the T3 classifiers trained on elynx (saved by ``elynx bench classify``): one minus the highest
  class probability, and the entropy of the probabilities;
- the T4 networks trained on elynx (saved by ``elynx bench sequence``): the same two, and the
  distance in the network's internal representation to the nearest elynx class centre;
- an isolation forest trained on elynx's light-curve features.

A higher score means "more likely unknown". For each score it reports the AUC (unknown against
known), and the share of unknowns caught when 95% of known objects pass. For full light curves
and for only the first days after the first detection (the run file's ``windows``), where the
test is harder and closer to how alert brokers work.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import LC_FEATURES, model_path
from .compare import derive
from .report import Report
from .stored import confusion_rows, roc_rows

logger = logging.getLogger(__name__)

DEFAULTS = {"keep_known": 0.95, "trees": 300, "seed": 0, "jobs": 16}


def entropy(p: np.ndarray) -> np.ndarray:
    """Entropy of each row of class probabilities (natural log).

    Parameters
    ----------
    p : array [n, k]

    Returns
    -------
    array [n]
    """
    p = np.clip(np.asarray(p, float), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def openset_metrics(score: np.ndarray, unknown: np.ndarray, keep_known: float = 0.95) -> dict:
    """How well a score separates unknown from known objects.

    Parameters
    ----------
    score : array
        Higher means more likely unknown.
    unknown : array of bool
    keep_known : float, default 0.95
        Share of known objects that must pass (score below the threshold).

    Returns
    -------
    dict
        ``auc`` (0.5 = no better than chance), ``caught`` (share of unknowns above the threshold),
        ``threshold``, ``n_known`` and ``n_unknown``.
    """
    from sklearn.metrics import roc_auc_score

    score, unknown = np.asarray(score, float), np.asarray(unknown, bool)
    ok = np.isfinite(score)
    score, unknown = score[ok], unknown[ok]
    out = {"n_known": int((~unknown).sum()), "n_unknown": int(unknown.sum())}
    if out["n_known"] == 0 or out["n_unknown"] == 0:
        return {**out, "auc": np.nan, "caught": np.nan, "threshold": np.nan}
    thr = float(np.quantile(score[~unknown], keep_known))
    return {
        **out,
        "auc": float(roc_auc_score(unknown, score)),
        "caught": float((score[unknown] > thr).mean()),
        "threshold": thr,
    }


def known_unknown(df: pd.DataFrame, cmap: BenchClassMap) -> pd.DataFrame:
    """ELAsTiCC rows of the shared or open-set classes, with an ``UNKNOWN`` column.

    Parameters
    ----------
    df : DataFrame
        ELAsTiCC features (``MODEL`` and ``SHARED`` columns).
    cmap : BenchClassMap

    Returns
    -------
    DataFrame
        The kept rows; ``UNKNOWN`` is True for open-set classes.
    """
    unknown = df["MODEL"].isin(list(cmap.open_set))
    known = df["SHARED"].fillna("").astype(str) != ""
    out = df[(unknown | known).to_numpy()].copy()
    out["UNKNOWN"] = unknown[(unknown | known).to_numpy()].to_numpy()
    return out.reset_index(drop=True)


def _windows(paths: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Window name -> (elynx features key, ELAsTiCC features key), as in T3."""
    out = {"all": ("elynx", "elasticc")}
    for k in paths:
        if k.startswith("elynx_") and f"elasticc_{k[6:]}" in paths:
            out[k[6:]] = (k, f"elasticc_{k[6:]}")
    return out


def score_features(cfg: dict, paths: dict[str, str], cmap: BenchClassMap) -> pd.DataFrame:
    """Scores from the saved T3 classifiers and an isolation forest, per ELAsTiCC object.

    Parameters
    ----------
    cfg : dict
        Run settings (``classify`` and ``openset`` sections).
    paths : dict
        Feature files (:func:`~elynx_data.benchmarks.run_features.run_features`).
    cmap : BenchClassMap

    Returns
    -------
    DataFrame
        Long table: window, source, level, features, model, score, MODEL, UNKNOWN, value and
        PREDICTED (the class it was put in; empty for the isolation forest).
    """
    import joblib
    from sklearn.ensemble import IsolationForest

    oc = {**DEFAULTS, **(cfg.get("openset") or {})}
    cc = cfg.get("classify") or {}
    folder = Path(cfg["run_dir"]) / "T3" / "models"
    variants = ["lc"] + (["lc+host"] if cc.get("host_features", True) else [])
    parts = []
    for wname, (ka, kb) in _windows(paths).items():
        b = known_unknown(derive(pd.read_parquet(paths[kb])), cmap)
        base = b[["MODEL", "UNKNOWN"]]

        def add(source, level, features, model, score, value, predicted=None, base=base):
            parts.append(base.assign(window=wname, source=source, level=level,  # noqa: B023
                                     features=features, model=model, score=score,
                                     value=np.asarray(value, float),
                                     PREDICTED="" if predicted is None
                                     else predicted))  # fmt: skip

        for level in ("fine", "broad"):
            for vname in variants:
                for kind in cc.get("models", ["rf", "lgbm"]):
                    path = model_path(folder, wname, level, vname, kind)
                    if not path.exists():
                        logger.warning("T9: no saved T3 model %s (run `elynx bench classify`)",
                                       path.name)  # fmt: skip
                        continue
                    saved = joblib.load(path)
                    x = b.reindex(columns=saved["columns"]).to_numpy(float)
                    p = saved["model"].predict_proba(x)
                    pred = np.asarray(saved["model"].classes_)[p.argmax(1)]
                    add("T3", level, vname, kind, "1 - max probability", 1 - p.max(1), pred)
                    add("T3", level, vname, kind, "entropy", entropy(p), pred)
        # isolation forest on elynx's light-curve features (missing values: elynx's medians)
        a = derive(pd.read_parquet(paths[ka]))
        cols = [c for c in LC_FEATURES if c in a and c in b]
        xa = a[cols].to_numpy(float)
        med = np.nanmedian(xa, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        xb = b[cols].to_numpy(float)
        xa = np.where(np.isfinite(xa), xa, med)
        xb = np.where(np.isfinite(xb), xb, med)
        forest = IsolationForest(n_estimators=int(oc["trees"]), random_state=int(oc["seed"]),
                                 n_jobs=int(oc["jobs"])).fit(xa)  # fmt: skip
        add("isolation forest", "", "lc", "iforest", "isolation score", -forest.score_samples(xb))
        logger.info("T9: features, window %s done (%d known, %d unknown)", wname,
                    int((~b["UNKNOWN"]).sum()), int(b["UNKNOWN"].sum()))  # fmt: skip
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _embed_export(net: Any, export_dir: Path, splits: list[str], use_photoz: bool,
                  device: Any, cut: float | None, batch_size: int = 1024) -> dict:  # fmt: skip
    """Probabilities and representations of every object of some splits of an export."""
    import torch

    from ..torch_data import make_loader
    from .sequence import _Encoder

    enc = _Encoder(export_dir, device)
    models = json.loads((Path(export_dir) / "manifest.json").read_text())["class_map"]["labels"]
    probs, embs, cls = [], [], []
    net.eval()
    with torch.no_grad():
        for split in splits:
            for b in make_loader(export_dir, split, batch_size=batch_size, in_memory=True):
                b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
                x, mask, obj = enc(b, use_photoz)
                if cut is not None:  # only points up to `cut` days after the first detection
                    mask = mask & (b["time"].float() <= cut)
                    x = x * mask[..., None]
                z = net.embed(x, mask, obj)
                probs.append(torch.softmax(net.head(z), -1).cpu().numpy())
                embs.append(z.cpu().numpy())
                cls.append(b["class"].long().cpu().numpy())
    c = np.concatenate(cls)
    return {"prob": np.concatenate(probs), "emb": np.concatenate(embs),
            "model": np.asarray(models)[c], "class": c}  # fmt: skip


def score_networks(cfg: dict, paths: dict[str, str], cmap: BenchClassMap) -> pd.DataFrame:
    """Scores from the saved T4 networks, per ELAsTiCC object (all of its export's splits).

    Parameters
    ----------
    cfg : dict
        Run settings (``sequence`` and ``openset`` sections).
    paths : dict
        Feature files (they list the subsample the exports hold).
    cmap : BenchClassMap

    Returns
    -------
    DataFrame
        As :func:`score_features`; empty if no saved network exists.
    """
    folder = Path(cfg["run_dir"]) / "T4" / "models"
    files = sorted(folder.glob("*.pt")) if folder.exists() else []
    if not files:
        logger.warning("T9: no saved T4 networks in %s (run `elynx bench sequence`)", folder)
        return pd.DataFrame()
    import torch

    from .sequence import _label_table, build_network, make_exports

    sc = cfg.get("sequence") or {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and sc.get("gpu_memory_gb"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(float(sc["gpu_memory_gb"]) * 2**30 / total,
                                                       1.0))  # fmt: skip
    ex = make_exports(cfg, paths)
    open_set = set(cmap.open_set)
    shared = cmap.elasticc_to_elynx()
    windows: dict[str, float | None] = {"all": None}
    windows.update({f"{float(w):g}d": float(w) for w in cfg.get("windows") or [] if w is not None})
    parts = []
    for f in files:
        saved = torch.load(f, map_location=dev, weights_only=False)
        net = build_network(saved["kind"], saved["n_in"], saved["n_obj"], len(saved["names"]))
        net.load_state_dict(saved["state"])
        net.to(dev)
        names = np.asarray(saved["names"])
        feats = "lc+photoz" if saved["use_photoz"] else "lc"
        for wname, cut in windows.items():
            ebs = int(sc.get("eval_batch_size", 1024))
            tr = _embed_export(net, ex["elynx"], ["train"], saved["use_photoz"], dev, cut, ebs)
            lab = _label_table(ex["elynx"], "elynx", saved["level"], cmap, list(names))[
                tr["class"]
            ]
            keep = lab >= 0
            emb, lab = tr["emb"][keep], lab[keep]
            mu, sd = emb.mean(0), emb.std(0) + 1e-6
            centres = np.stack([((emb[lab == k] - mu) / sd).mean(0) for k in range(len(names))
                                if (lab == k).any()])  # fmt: skip
            te = _embed_export(net, ex["elasticc"], ["train", "val", "test"],
                               saved["use_photoz"], dev, cut, ebs)  # fmt: skip
            unknown = np.isin(te["model"], list(open_set))
            known = np.array([bool(shared.get(m, "")) for m in te["model"]])
            sel = unknown | known
            z = (te["emb"][sel] - mu) / sd
            dist = np.sqrt(((z[:, None, :] - centres[None]) ** 2).sum(-1)).min(1)
            p = te["prob"][sel]
            base = pd.DataFrame({"MODEL": te["model"][sel], "UNKNOWN": unknown[sel]})
            pred = names[p.argmax(1)]
            for score, value in (("1 - max probability", 1 - p.max(1)), ("entropy", entropy(p)),
                                 ("distance to nearest class", dist)):  # fmt: skip
                parts.append(base.assign(window=wname, source="T4", level=saved["level"],
                                         features=feats, model=saved["kind"], score=score,
                                         value=value, PREDICTED=pred))  # fmt: skip
        logger.info("T9: network %s done", f.name)
    return pd.concat(parts, ignore_index=True)


def summarize(scores: pd.DataFrame, keep_known: float = 0.95) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics per score, and per unknown class.

    Parameters
    ----------
    scores : DataFrame
        From :func:`score_features` and :func:`score_networks`.
    keep_known : float

    Returns
    -------
    (summary, per_class)
        ``summary``: one row per (window, source, level, features, model, score) with AUC and the
        share caught. ``per_class``: per unknown class, its AUC against all known objects, the
        share caught, and the class it is most often put in (and how often).
    """
    keys = ["window", "source", "level", "features", "model", "score"]
    rows, per = [], []
    for k, g in scores.groupby(keys, sort=False):
        m = openset_metrics(g["value"].to_numpy(), g["UNKNOWN"].to_numpy(), keep_known)
        rows.append({**dict(zip(keys, k, strict=True)), **m})
        kn = g[~g["UNKNOWN"]]
        for cls, gu in g[g["UNKNOWN"]].groupby("MODEL"):
            both = pd.concat([kn, gu])
            mc = openset_metrics(both["value"].to_numpy(), both["UNKNOWN"].to_numpy(), keep_known)
            top = gu["PREDICTED"].value_counts(normalize=True)
            per.append({**dict(zip(keys, k, strict=True)), "class": cls, "n": len(gu),
                        "auc": mc["auc"], "caught": float((gu["value"] > m["threshold"]).mean()),
                        "put_in": top.index[0] if len(top) and top.index[0] else "",
                        "put_in_share": float(top.iloc[0]) if len(top) and top.index[0]
                        else np.nan})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(per)


def curves(scores: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """ROC curves of every score, and where the unknown objects are put (full light curves).

    Parameters
    ----------
    scores : DataFrame
        From :func:`score_features` and :func:`score_networks`.

    Returns
    -------
    (roc, confusion)
        ``roc``: binned ROC curves (unknown = positive), one per (window, source, level,
        features, model, score). ``confusion``: for window "all" and the classifiers' scores,
        counts of each unknown class (``true``) by the known class it is put in (``pred``).
    """
    keys = ["window", "source", "level", "features", "model", "score"]
    roc: list[dict] = []
    confusion: list[dict] = []
    seen: set[tuple] = set()
    for k, g in scores.groupby(keys, sort=False):
        lab = dict(zip(keys, k, strict=True))
        roc += roc_rows(g["UNKNOWN"].to_numpy(), g["value"].to_numpy(), lab)
        un = g[g["UNKNOWN"] & (g["PREDICTED"].astype(str) != "")]
        # every score of one classifier puts objects in the same class: count them once
        if lab["window"] == "all" and len(un) and k[:-1] not in seen:
            seen.add(k[:-1])
            lab = {c: v for c, v in lab.items() if c != "score"}
            confusion += confusion_rows(un["MODEL"], un["PREDICTED"], lab)
    return roc, confusion


def run_openset(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T9 and write its report to ``<run_dir>/T9``.

    Needs the models saved by ``elynx bench classify`` (T3) and, for the network scores,
    ``elynx bench sequence`` (T4).

    Parameters
    ----------
    cfg : dict
        Run settings (``openset`` section; see the shipped run file).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    import matplotlib.pyplot as plt

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    oc = {**DEFAULTS, **(cfg.get("openset") or {})}
    sc = score_features(cfg, paths, cmap)
    if not len(sc) or not (sc["source"] == "T3").any():
        raise FileNotFoundError(
            "T9 needs the classifiers saved by T3: run `elynx bench classify` first"
        )
    sn = score_networks(cfg, paths, cmap)
    scores = pd.concat([sc, sn], ignore_index=True)
    summary, per_class = summarize(scores, float(oc["keep_known"]))
    rep = Report(Path(cfg["run_dir"]) / "T9", "T9: unknown classes (open set)", cfg)
    keep = f"{100 * float(oc['keep_known']):g}%"
    rep.section(
        "How to read this",
        "Every ELAsTiCC object of the shared classes (known) and of the classes elynx doesn't "
        "simulate (unknown: AGN, variable stars, dwarf novae, flares, microlensing) is scored by "
        "models trained on elynx only; a higher score means more likely unknown. `auc`: the "
        "chance that a random unknown object scores higher than a random known one (0.5 = "
        "chance, 1 = perfect). `caught`: the share of unknowns above the threshold that lets "
        f"{keep} of known objects pass. `window`: full light curves (`all`) or only the first "
        "days after the first detection. T3 and T4 scores use the models saved by those tests "
        "(first seed).",
    )
    if not len(sn):
        rep.section("Networks", "No saved T4 networks: run `elynx bench sequence` for them.")
    rep.section("Scores")
    rep.table(summary.set_index("window"))
    # the best T3 classifier on full light curves, whatever its class level and features
    main = summary[(summary["source"] == "T3") & (summary["window"] == "all")]
    if len(main):
        best = main.sort_values("auc", ascending=False).iloc[0]
        sel = (per_class["window"] == "all") & (per_class["source"] == "T3")
        for k in ("level", "features", "model", "score"):
            sel &= per_class[k] == best[k]
        rep.section(
            "Per unknown class",
            f"For the best T3 score on full light curves ({best['model']}, {best['score']}, "
            f"{best['level']} classes, {best['features']} features): each unknown class against "
            "all known objects, and the known class it is most often put in.",
        )
        rep.table(per_class[sel][["class", "n", "auc", "caught", "put_in", "put_in_share"]]
                  .set_index("class"))  # fmt: skip
        pick = (scores["window"] == "all") & (scores["source"] == "T3")
        pick &= (scores["level"] == best["level"]) & (scores["features"] == best["features"])
        pick &= (scores["model"] == best["model"]) & (scores["score"] == best["score"])
        g = scores[pick]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bins = np.linspace(g["value"].min(), g["value"].max(), 40).tolist()
        ax.hist(g.loc[~g["UNKNOWN"], "value"], bins, density=True, alpha=0.6, label="known")
        ax.hist(g.loc[g["UNKNOWN"], "value"], bins, density=True, alpha=0.6, label="unknown")
        ax.axvline(best["threshold"], color="k", lw=1, ls="--", label=f"{keep} of known pass")
        ax.set_xlabel(best["score"])
        ax.set_ylabel("density")
        ax.legend()
        rep.figure(
            fig,
            "scores_best_t3",
            f"{best['model']}, {best['score']} ({best['level']}, "
            f"{best['features']}): known and unknown",
        )
        plt.close(fig)
    rep.section("All per-class results")
    rep.table(per_class.set_index("class"))
    rep.add_numbers("summary", summary.to_dict("records"))
    rep.add_numbers("per_class", per_class.to_dict("records"))
    roc, confusion = curves(scores)
    rep.add_numbers("roc", roc)
    rep.add_numbers("confusion", confusion)
    path = rep.write()
    logger.info("T9 report: %s", path)
    return path
