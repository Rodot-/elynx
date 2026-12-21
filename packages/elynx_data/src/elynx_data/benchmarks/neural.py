"""Network versions of T5 and T8 (issue #107), with T4's networks.

**T5 with networks** (report in ``T5nn``): estimate redshift, peak time and brightness, and SALT2
x1 and c, from the light-curve points; train on elynx, test on ELAsTiCC.

- **Data:** T4's exports (the same subsample, LSST points only, split per class into train 70%,
  val 10% and test 20%). Targets are T5's (:func:`~elynx_data.benchmarks.regress.targets`), with
  T5's rule that each class is used only inside the redshift range both sides cover; objects
  outside it, or of classes the two sides don't share, have no targets and are left out.
- **Network:** T4's GRU or transformer with one output pair per target: a mean and a log width.
  Trained with the Gaussian negative log-likelihood on targets scaled by the training mean and
  spread; a missing target (x1 and c outside SNIa-SALT2) adds nothing to the loss. Early stopping
  on the training side's validation loss.
- **Variants:** ``lc`` (light curve only) and ``lc+photoz`` (plus the host photo-z and its
  error). As in T5, redshift is not scored when the photo-z is an input.
- **Runs:** ``transfer`` (trained on elynx, tested on ELAsTiCC's test split), ``upper`` (trained
  and tested on ELAsTiCC), ``elynx`` (trained and tested on elynx) and ``mean`` (the training
  mean and spread of elynx).
- **Scores:** T5's bias, NMAD and outlier fraction, and calibration: ``cover68`` and ``cover95``,
  the share of objects whose true value lies within 1 and 1.96 stated widths of the prediction
  (ideal 0.68 and 0.95), ``pull_nmad``, the typical size of (true - predicted) / width (ideal
  1), and ``nll``, the mean negative log-likelihood in units of the training spread (lower is
  better).

**T8 with networks** (report in ``T8nn``): survey transfer inside elynx, as T8, with networks.

- **Data:** one export of the training dataset with every survey (real and randomized), T8's
  subsample. The test objects are T8's test objects of its first seed, so trees and networks are
  scored on the same objects; 1/8 of the rest is the validation split.
- **One survey at a time:** each object in a batch is shown through one survey, drawn at random
  from the training set's surveys that detected it; times count from that survey's first
  detection, and longer curves are thinned evenly to ``max_points``. So every object counts
  once per epoch, like T8's weights. Tests use only the held-out survey's points.
- **Training sets:** T8's: ``a`` (LSST), ``b`` (the real surveys except the held-out one),
  ``c`` (the randomized surveys), ``d`` (b + c) and ``self`` (the held-out survey).
- **Labels and scores:** T8's: every elynx class (``fine``) or the groups (``broad``); balanced
  accuracy.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import scores, split
from .progress import Steps
from .regress import TARGETS, common_range, metrics, targets
from .report import Report
from .sequence import _Encoder, build_network, make_exports

logger = logging.getLogger(__name__)

#: widths that make the 68% and 95% intervals of a Gaussian
K68, K95 = 1.0, 1.959964


def _device(sc: dict) -> Any:
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and sc.get("gpu_memory_gb"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(float(sc["gpu_memory_gb"]) * 2**30 / total,
                                                       1.0))  # fmt: skip
    return dev


# ---------------------------------------------------------------------------------------------
# T5 with networks
# ---------------------------------------------------------------------------------------------


def target_tables(
    cfg: dict, paths: dict[str, str], cmap: BenchClassMap, force: bool = False
) -> dict[str, pd.DataFrame]:
    """T5's targets of every subsample object, keyed by MODEL and SNID (cached in the run folder).

    Parameters
    ----------
    cfg : dict
        Run settings (``train`` is the elynx dataset, for peak magnitudes).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap
    force : bool
        Remake the cached tables.

    Returns
    -------
    dict
        Side -> DataFrame with MODEL, SNID and one column per target (NaN: no target, including
        every object outside the shared classes' common redshift range).
    """
    from .compare import derive

    folder = Path(cfg["run_dir"]) / "T5nn"
    files = {s: folder / f"targets_{s}.parquet" for s in ("elynx", "elasticc")}
    if all(f.exists() for f in files.values()) and not force:
        return {s: pd.read_parquet(f) for s, f in files.items()}
    a = derive(pd.read_parquet(paths["elynx"]))
    b = derive(pd.read_parquet(paths["elasticc"]))
    a = a.assign(SHARED=a["SHARED"].fillna(""))
    b = b.assign(SHARED=b["MODEL"].map(cmap.elasticc_to_elynx()).fillna(""))
    sa, sb = (a["SHARED"] != "").to_numpy(), (b["SHARED"] != "").to_numpy()
    ka, kb = common_range(a.loc[sa, "SIM_REDSHIFT_CMB"], a.loc[sa, "SHARED"],
                          b.loc[sb, "SIM_REDSHIFT_CMB"], b.loc[sb, "SHARED"])  # fmt: skip
    keep_a, keep_b = np.zeros(len(a), bool), np.zeros(len(b), bool)
    keep_a[np.nonzero(sa)[0][ka]] = True
    keep_b[np.nonzero(sb)[0][kb]] = True
    out = {}
    for side, df, keep, ds in (("elynx", a, keep_a, cfg.get("train")),
                               ("elasticc", b, keep_b, None)):  # fmt: skip
        t = pd.DataFrame(np.nan, index=df.index, columns=TARGETS)
        sub = df[keep]
        if len(sub):
            t.loc[sub.index] = targets(sub, side, ds)[TARGETS].to_numpy(float)
        t.insert(0, "SNID", df["SNID"].astype(str))
        t.insert(0, "MODEL", df["MODEL"].astype(str))
        out[side] = t.reset_index(drop=True)
    folder.mkdir(parents=True, exist_ok=True)
    for s, f in files.items():
        out[s].to_parquet(f)
    return out


def aligned_targets(export_dir: Path, split_name: str, side: str, table: pd.DataFrame) -> Any:
    """The targets of each object of one export split, in the split's order.

    Parameters
    ----------
    export_dir : Path
        A T4 export.
    split_name : {"train", "val", "test"}
    side : {"elynx", "elasticc"}
        ELAsTiCC's feature rows name objects ``MODEL:SNID``.
    table : DataFrame
        From :func:`target_tables`.

    Returns
    -------
    ndarray
        [objects in the split, targets]; NaN where there is no target.
    """
    from ..torch_data import make_loader

    labels = json.loads((Path(export_dir) / "manifest.json").read_text())["class_map"]["labels"]
    look = table.set_index(["MODEL", "SNID"])[TARGETS]
    loader = make_loader(export_dir, split_name, batch_size=4096)
    out = np.full((len(loader.dataset), len(TARGETS)), np.nan)
    for b in loader:
        idx = b["index"].numpy()
        models = np.asarray(labels)[b["class"].numpy()]
        keys = loader.dataset.keys(idx)
        snid = [f"{m}:{k[1]}" if side == "elasticc" else str(k[1]) for m, k in
                zip(models, keys, strict=True)]  # fmt: skip
        rows = look.reindex(pd.MultiIndex.from_arrays([models, snid]))
        out[idx] = rows.to_numpy(float)
    return out


def calibration(true: np.ndarray, pred: np.ndarray, width: np.ndarray, scale: float) -> dict:
    """Calibration scores of predictions with stated Gaussian widths.

    Parameters
    ----------
    true, pred, width : ndarray
        True values, predicted means and stated widths (1 sigma).
    scale : float
        The training spread; ``nll`` is in these units.

    Returns
    -------
    dict
        ``cover68``, ``cover95``, ``pull_nmad`` and ``nll``.
    """
    pull = (true - pred) / width
    med = np.median(pull)
    w = width / scale
    nll = 0.5 * pull**2 + np.log(w) + 0.5 * math.log(2 * math.pi)
    return {
        "cover68": float(np.mean(np.abs(pull) <= K68)),
        "cover95": float(np.mean(np.abs(pull) <= K95)),
        "pull_nmad": float(1.4826 * np.median(np.abs(pull - med))),
        "nll": float(np.mean(nll)),
    }


def train_regressor(
    train_dir: Path,
    y_train: np.ndarray,
    y_val: np.ndarray,
    kind: str,
    use_photoz: bool,
    seed: int,
    sc: dict,
    device: Any,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """Train one network that predicts every target with a width.

    Parameters
    ----------
    train_dir : Path
        A T4 export (``train`` split to train on, ``val`` for early stopping).
    y_train, y_val : ndarray
        From :func:`aligned_targets` for the two splits.
    kind : {"gru", "transformer"}
    use_photoz : bool
    seed : int
    sc : dict
        Settings (epochs, patience, batch size, learning rate).
    device : torch.device

    Returns
    -------
    tuple
        (network, encoder, training means, training spreads).
    """
    import torch

    from ..torch_data import make_loader

    torch.manual_seed(seed)
    mean = np.nanmean(y_train, axis=0)
    std = np.nanstd(y_train, axis=0)
    mean, std = np.nan_to_num(mean), np.where(np.isfinite(std) & (std > 0), std, 1.0)
    yt = torch.as_tensor((y_train - mean) / std, dtype=torch.float32, device=device)
    yv = torch.as_tensor((y_val - mean) / std, dtype=torch.float32, device=device)
    enc = _Encoder(train_dir, device)
    n_t = len(TARGETS)
    net = build_network(kind, 6, 4 if use_photoz else 0, 2 * n_t).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc.get("lr", 1e-3)), weight_decay=1e-4)
    tr = make_loader(train_dir, "train", batch_size=int(sc.get("batch_size", 256)),
                     in_memory=True, seed=seed)  # fmt: skip
    va = make_loader(train_dir, "val", batch_size=256, in_memory=True)

    def run(loader, ys, train):
        net.train(train)
        tot, n = 0.0, 0
        for b in loader:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            y = ys[b["index"].long()]
            ok = torch.isfinite(y)
            keep = ok.any(1)
            if not keep.any():
                continue
            x, mask, obj = enc(b, use_photoz)
            with torch.set_grad_enabled(train):
                out = net(x[keep], mask[keep], None if obj is None else obj[keep])
                loss = gaussian_nll(out, y[keep], ok[keep])
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            tot += float(loss.detach()) * int(ok[keep].sum())
            n += int(ok[keep].sum())
        return tot / max(n, 1)

    best, best_state, bad, epoch = math.inf, None, 0, 0
    for epoch in range(int(sc.get("epochs", 100))):
        tr.set_epoch(epoch)
        run(tr, yt, True)
        v = run(va, yv, False)
        if v < best:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(sc.get("patience", 8)):
                break
    net.load_state_dict(best_state)
    logger.info("T5nn %s %s photoz=%s seed %d: best val NLL %.3f, %d epochs", train_dir.name,
                kind, use_photoz, seed, best, epoch + 1)  # fmt: skip
    return net, enc, mean, std


def gaussian_nll(out: Any, y: Any, ok: Any, per_object: bool = False) -> Any:
    """Mean Gaussian negative log-likelihood over the targets present.

    Parameters
    ----------
    out : Tensor
        [B, 2 T]: means, then log widths.
    y : Tensor
        [B, T] scaled targets (NaN where missing).
    ok : Tensor
        [B, T] bool, True where a target is present.
    per_object : bool
        Return one value per object (summed over its targets) instead of the mean.

    Returns
    -------
    Tensor
        A scalar, or [B] with ``per_object``.
    """
    import torch

    n_t = y.shape[1]
    mu, logs = out[:, :n_t], out[:, n_t:].clamp(-7.0, 5.0)
    r = (torch.nan_to_num(y) - mu) * torch.exp(-logs)
    nll = 0.5 * r**2 + logs
    if per_object:
        return (nll * ok).sum(1)
    return (nll * ok).sum() / ok.sum().clamp(min=1)


def predict_regressor(
    net: Any,
    test_dir: Path,
    enc: Any,
    use_photoz: bool,
    mean: np.ndarray,
    std: np.ndarray,
    device: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted means and widths for the test split of an export, in the targets' units.

    Parameters
    ----------
    net : torch.nn.Module
    test_dir : Path
    enc : _Encoder or None
        The training export's encoder if ``test_dir`` is the training export, else None.
    use_photoz : bool
    mean, std : ndarray
        Training means and spreads.
    device : torch.device

    Returns
    -------
    tuple of ndarray
        (means, widths), each [test objects, targets] in the split's order.
    """
    import torch

    from ..torch_data import make_loader

    enc = enc or _Encoder(test_dir, device)
    te = make_loader(test_dir, "test", batch_size=256, in_memory=True)
    n_t = len(TARGETS)
    mu = np.zeros((len(te.dataset), n_t))
    sd = np.zeros((len(te.dataset), n_t))
    net.eval()
    with torch.no_grad():
        for b in te:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            x, mask, obj = enc(b, use_photoz)
            out = net(x, mask, obj).cpu().numpy()
            idx = b["index"].cpu().numpy()
            mu[idx] = out[:, :n_t] * std + mean
            sd[idx] = np.exp(np.clip(out[:, n_t:], -7.0, 5.0)) * std
    return mu, sd


def score_regression(
    y: np.ndarray, mu: np.ndarray, sd: np.ndarray, std: np.ndarray, skip: set[str]
) -> list[dict]:
    """T5's scores and calibration for each target.

    Parameters
    ----------
    y, mu, sd : ndarray
        True values, predicted means and widths, [objects, targets].
    std : ndarray
        Training spreads (units of ``nll``).
    skip : set of str
        Targets not to score.

    Returns
    -------
    list of dict
        One row per target with at least 50 test objects.
    """
    rows = []
    for j, t in enumerate(TARGETS):
        ok = np.isfinite(y[:, j])
        if t in skip or ok.sum() < 50:
            continue
        r = {"target": t, **metrics(y[ok, j], mu[ok, j], t)}
        r.update(calibration(y[ok, j], mu[ok, j], sd[ok, j], float(std[j])))
        rows.append(r)
    return rows


def run_regress_nn(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T5 with networks and write its report to ``<run_dir>/T5nn``.

    Parameters
    ----------
    cfg : dict
        Run settings (``regress_nn`` section; the exports use ``sequence``'s settings).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    rc = cfg.get("regress_nn") or {}
    dev = _device(rc)
    ex = make_exports(cfg, paths)
    tables = target_tables(cfg, paths, cmap)
    y = {(s, sp): aligned_targets(ex[s], sp, s, tables[s])
         for s in ("elynx", "elasticc") for sp in ("train", "val", "test")}  # fmt: skip
    rows = []
    variants = [False, True] if rc.get("host_features", True) else [False]
    n_models, n_seeds = (
        len(rc.get("models", ["gru", "transformer"])),
        len(rc.get("seeds", [0, 1, 2])),
    )
    steps = Steps("T5nn", n_models * len(variants) * n_seeds)
    for kind in rc.get("models", ["gru", "transformer"]):
        for use_photoz in variants:
            skip = {"z"} if use_photoz else set()
            feat = "lc+photoz" if use_photoz else "lc"
            for seed in [int(s) for s in rc.get("seeds", [0, 1, 2])]:
                steps(f"{kind} {feat} seed {seed}")
                common = dict(kind=kind, use_photoz=use_photoz, seed=seed, sc=rc, device=dev)
                na, ea, ma, sa = train_regressor(ex["elynx"], y["elynx", "train"],
                                                 y["elynx", "val"], **common)  # fmt: skip
                nb, eb, mb, sb = train_regressor(ex["elasticc"], y["elasticc", "train"],
                                                 y["elasticc", "val"], **common)  # fmt: skip
                runs = {
                    "transfer": (
                        predict_regressor(na, ex["elasticc"], None, use_photoz, ma, sa, dev),
                        "elasticc",
                        sa,
                    ),  # fmt: skip
                    "elynx": (
                        predict_regressor(na, ex["elynx"], ea, use_photoz, ma, sa, dev),
                        "elynx",
                        sa,
                    ),  # fmt: skip
                    "upper": (
                        predict_regressor(nb, ex["elasticc"], eb, use_photoz, mb, sb, dev),
                        "elasticc",
                        sb,
                    ),  # fmt: skip
                }
                if kind == rc.get("models", ["gru"])[0] and not use_photoz:
                    yt = y["elasticc", "test"]
                    runs["mean"] = ((np.broadcast_to(ma, yt.shape), np.broadcast_to(sa, yt.shape)),
                                    "elasticc", sa)  # fmt: skip
                for rn, ((mu, sd), side, std) in runs.items():
                    for r in score_regression(y[side, "test"], mu, sd, std, skip):
                        rows.append({"model": "mean" if rn == "mean" else kind,
                                     "features": feat, "run": rn, "seed": seed, **r})  # fmt: skip
    return write_regress_report(cfg, rows)


def write_regress_report(cfg: dict, rows: list[dict]) -> Path:
    """Write the T5nn report from its scored runs.

    Parameters
    ----------
    cfg : dict
    rows : list of dict
        One row per (model, features, run, seed, target).

    Returns
    -------
    Path
        The report file.
    """
    res = pd.DataFrame(rows)
    keys = ["target", "model", "features", "run"]
    summ = res.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summ.columns = ["_".join(map(str, c)) for c in summ.columns]
    summ = summ.reset_index()
    rep = Report(Path(cfg["run_dir"]) / "T5nn", "T5 with networks: regression", cfg)
    rep.section(
        "How to read this",
        "As T5, with T4's networks reading the light-curve points and stating a width (1 sigma) "
        "for each estimate. `transfer`: trained on elynx, tested on ELAsTiCC's test split; "
        "`upper`: trained and tested on ELAsTiCC; `elynx`: trained and tested on elynx; `mean`: "
        "elynx's training mean and spread. Bias and NMAD as in T5 (redshift: divided by 1 + z). "
        "Calibration: `cover68` and `cover95` are the shares of objects within 1 and 1.96 stated "
        "widths (ideal 0.68 and 0.95); `pull_nmad` is the typical size of the error in widths "
        "(ideal 1: above 1 the widths are too small, below 1 too large); `nll` is the mean "
        "negative log-likelihood in units of the training spread (lower is better). Redshift is "
        "not scored with the photo-z as an input. Means and spreads over seeds.",
    )
    show = ["bias_mean", "nmad_mean", "outliers_mean", "cover68_mean", "cover95_mean",
            "pull_nmad_mean", "nll_mean", "nmad_std"]  # fmt: skip
    rep.section("Results (mean over seeds)")
    rep.table(summ.set_index("target")[["model", "features", "run"] +
                                       [c for c in show if c in summ]])  # fmt: skip
    rep.add_numbers("runs", rows)
    path = rep.write()
    logger.info("T5nn report: %s", path)
    return path


# ---------------------------------------------------------------------------------------------
# T8 with networks
# ---------------------------------------------------------------------------------------------


def survey_export(cfg: dict, cmap: BenchClassMap, force: bool = False) -> Path:
    """Export T8's objects with every survey, split with T8's first-seed test objects.

    Parameters
    ----------
    cfg : dict
        Run settings (``surveys`` and ``surveys_nn`` sections; ``train`` is the dataset).
    cmap : BenchClassMap
    force : bool
        Remake an existing export.

    Returns
    -------
    Path
        The export folder (``<run_dir>/exports_t8``).
    """
    from ..catalog import Catalog
    from ..classmap import ClassMap
    from ..export import export
    from ..prepare import Prepare
    from ..splits import Split
    from .survey_transfer import survey_features

    sc, nc = cfg.get("surveys") or {}, cfg.get("surveys_nn") or {}
    folder = Path(cfg["run_dir"]) / "exports_t8"
    if (folder / "manifest.json").exists() and not force:
        return folder
    df = pd.read_parquet(survey_features(cfg, cmap), columns=["MODEL", "SNID"])
    obj = df.drop_duplicates().reset_index(drop=True)
    seeds = [int(s) for s in sc.get("seeds", [0, 1, 2])]
    test = split(obj["MODEL"], float(sc.get("test_fraction", 0.2)), seeds[0])
    rng = np.random.default_rng(int(nc.get("split_seed", 0)))
    lab = np.where(test, "test", "train").astype(object)
    for _, members in obj[~test].groupby("MODEL").groups.items():
        rows = np.asarray(members)
        k = int(round(len(rows) / 8))
        lab[rng.choice(rows, k, replace=False)] = "val"
    obj = obj.assign(split=lab)
    cat = Catalog.open(cfg["train"])
    keys = cat.table[["DATASET", "MODEL", "SNID"]].astype({"SNID": str})
    m = keys.merge(obj, how="left", on=["MODEL", "SNID"])
    keep = m["split"].notna().to_numpy()
    cat = cat._subset(keep)
    split_tab = m[keep][["DATASET", "SNID", "MODEL", "split"]].reset_index(drop=True)
    sp = Split.from_table(split_tab, cat)
    models = sorted(cat.table["MODEL"].unique())
    prep = Prepare(
        points=["time", "flux", "flux_err", "band", "detected"],
        surveys=None,
        window=None,
        anchor="first_detection",
        max_points=int(nc.get("export_max_points", 20000)),
        shorten="even",
        targets=["class"],
        classes=ClassMap("models_t8", {mm: [mm] for mm in models}),
        band_features=["curve_summary"],
    )
    export(cat, sp, prep, folder, overwrite=True, log=logger.info)
    return folder


def survey_redshifts(export_dir: Path, table: pd.DataFrame) -> dict[str, np.ndarray]:
    """The true redshift of each object of each split of the T8 export, in the split's order.

    Parameters
    ----------
    export_dir : Path
        The T8 export.
    table : DataFrame
        T8's feature rows, with ``MODEL``, ``SNID`` and ``SIM_REDSHIFT_CMB``.

    Returns
    -------
    dict
        Split name -> ndarray of redshifts (NaN where unknown).
    """
    from ..torch_data import make_loader

    labels = json.loads((Path(export_dir) / "manifest.json").read_text())["class_map"]["labels"]
    t = table.assign(SNID=table["SNID"].astype(str)).drop_duplicates(["MODEL", "SNID"])
    look = t.set_index(["MODEL", "SNID"])["SIM_REDSHIFT_CMB"]
    out = {}
    for name in ("train", "val", "test"):
        loader = make_loader(export_dir, name, batch_size=4096)
        z = np.full(len(loader.dataset), np.nan)
        for b in loader:
            idx = b["index"].numpy()
            models = np.asarray(labels)[b["class"].numpy()]
            snid = [str(k[1]) for k in loader.dataset.keys(idx)]
            z[idx] = look.reindex(pd.MultiIndex.from_arrays([models, snid])).to_numpy(float)
        out[name] = z
    return out


def one_survey(
    b: dict, allowed: Any, gen: Any, max_points: int, random: bool = True
) -> tuple[dict, Any] | None:
    """Show each object of a batch through one survey.

    Parameters
    ----------
    b : dict
        A padded batch with ``time``, ``flux``, ``flux_err``, ``band``, ``detected``,
        ``survey`` and ``mask``.
    allowed : Tensor
        [surveys] bool: the surveys that may be shown.
    gen : torch.Generator or None
        For the random choice (None: the first allowed survey that detected the object).
    max_points : int
        Longer curves are thinned evenly to this many points.
    random : bool
        Draw the survey at random (training) or take the only allowed one (testing).

    Returns
    -------
    tuple or None
        (the new batch, objects kept as a bool [B]), or None if no object has a detection in an
        allowed survey. Times count from the chosen survey's first detection.
    """
    import torch

    mask = b["mask"].bool()
    surv = b["survey"].long()
    if surv.dim() == 1:  # one survey number per band
        surv = surv[b["band"].long().clamp(min=0)]
    det = b["detected"].bool() & mask & allowed[surv]
    n_s = allowed.shape[0]
    pres = torch.zeros(mask.shape[0], n_s, device=mask.device)
    pres.scatter_add_(1, surv.clamp(min=0) * det, det.float())
    pres = (pres > 0).float()
    kept = pres.sum(1) > 0
    if not kept.any():
        return None
    if random:
        pick = torch.multinomial(pres[kept], 1, generator=gen).squeeze(1)
    else:
        pick = pres[kept].argmax(1)
    sub = {k: v[kept] for k, v in b.items() if hasattr(v, "dim") and v.dim() >= 1
           and v.shape[0] == mask.shape[0]}  # fmt: skip
    m = sub["mask"].bool() & (surv[kept] == pick[:, None])
    t = sub["time"].float()
    dt = torch.where(m & sub["detected"].bool(), t, torch.full_like(t, math.inf))
    t0 = dt.min(1).values
    n = m.sum(1)
    step = torch.clamp(torch.ceil(n.float() / max_points), min=1).long()
    rank = torch.cumsum(m.long(), 1) - 1
    m = m & (rank % step[:, None] == 0)
    order = torch.argsort((~m).to(torch.int8), dim=1, stable=True)
    length = int(m.sum(1).max())
    order = order[:, :length]
    out = {}
    for k in ("time", "flux", "flux_err", "band", "detected"):
        out[k] = torch.gather(sub[k], 1, order)
    out["time"] = out["time"] - t0[:, None]
    out["mask"] = torch.arange(length, device=m.device)[None, :] < m.sum(1)[:, None]
    out["class"] = sub["class"]
    out["index"] = sub["index"]
    return out, kept


def train_survey_classifier(
    export_dir: Path,
    allowed: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    kind: str,
    seed: int,
    nc: dict,
    device: Any,
    enc: Any,
    loaders: dict,
    z: dict | None = None,
) -> Any:
    """Train one network on the given surveys of the training objects.

    Parameters
    ----------
    export_dir : Path
        The T8 export.
    allowed : ndarray
        [surveys] bool: the training set's surveys.
    labels : ndarray
        Export class number -> label number (-1: not used).
    n_classes : int
    kind : {"gru", "transformer"}
    seed : int
    nc : dict
        ``surveys_nn`` settings.
    device : torch.device
    enc : _Encoder
        The export's encoder.
    loaders : dict
        ``train`` and ``val`` loaders of the export.
    z : dict, optional
        Split name -> true redshifts (from :func:`survey_redshifts`). If given, the network
        estimates redshift (a mean and a width, Gaussian likelihood, each object weighted like
        the classes) instead of the class, and keeps the epoch with the lowest validation
        NMAD; its training mean and spread are kept as ``net.z_scale``.

    Returns
    -------
    torch.nn.Module
        The network with the best validation score.
    """
    import torch

    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    allow = torch.as_tensor(allowed, device=device)
    lab = torch.as_tensor(labels, device=device)
    mp = int(nc.get("max_points", 400))
    counts = torch.zeros(n_classes, device=device)
    for b in loaders["train"]:
        y = lab[b["class"].long().to(device)]
        counts += torch.bincount(y[y >= 0], minlength=n_classes).float()
    weight = (counts.sum() / counts.clamp(min=1) / n_classes).clamp(max=50)
    net = build_network(kind, 6, 0, 2 if z is not None else n_classes).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(nc.get("lr", 1e-3)), weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)
    zt: dict[str, Any] = {}
    if z is not None:
        zm, zs = float(np.nanmean(z["train"])), float(np.nanstd(z["train"]))
        net.z_scale = (zm, zs)
        zt = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in z.items()}

    def run(loader, train, g, split_name):
        net.train(train)
        ys, ps = [], []
        for b in loader:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            got = one_survey(b, allow, g, mp)
            if got is None:
                continue
            bb, _ = got
            y = lab[bb["class"].long()]
            ok = y >= 0
            if z is not None:
                zz = zt[split_name][bb["index"].long()]
                ok = ok & torch.isfinite(zz)
            if not ok.any():
                continue
            x, mask, _ = enc(bb, False)
            with torch.set_grad_enabled(train):
                out = net(x[ok], mask[ok])
                if train:
                    if z is None:
                        loss = lossf(out, y[ok])
                    else:
                        w = weight[y[ok]]
                        nll = gaussian_nll(out, ((zz[ok] - zm) / zs)[:, None],
                                           torch.ones_like(w, dtype=torch.bool)[:, None],
                                           per_object=True)  # fmt: skip
                        loss = (nll * w).sum() / w.sum()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            if z is None:
                ys.append(y[ok].cpu().numpy())
                ps.append(out.argmax(-1).detach().cpu().numpy())
            else:
                ys.append(zz[ok].cpu().numpy())
                ps.append(out[:, 0].detach().cpu().numpy() * zs + zm)
        return np.concatenate(ys), np.concatenate(ps)

    best, best_state, bad, epoch = -math.inf, None, 0, 0
    for epoch in range(int(nc.get("epochs", 100))):
        loaders["train"].set_epoch(epoch)
        run(loaders["train"], True, gen, "train")
        gv = torch.Generator(device=device)
        gv.manual_seed(12345)  # the same validation views every epoch
        yv, pv = run(loaders["val"], False, gv, "val")
        if z is None:
            ba = scores(yv, pv)["balanced_accuracy"]
        else:
            ba = -metrics(yv, pv, "z")["nmad"]
        if ba > best:
            best, bad = ba, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(nc.get("patience", 8)):
                break
    net.load_state_dict(best_state)
    logger.info("T8nn %s%s seed %d: best val %.3f, %d epochs", kind,
                " redshift" if z is not None else "", seed, best, epoch + 1)  # fmt: skip
    return net


def test_survey_classifier(
    net: Any, loader: Any, survey: int, n_surveys: int, labels: np.ndarray, nc: dict,
    device: Any, enc: Any, z: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:  # fmt: skip
    """Predict the test objects from one survey's points only.

    Parameters
    ----------
    net : torch.nn.Module
    loader : Loader
        The export's test loader.
    survey : int
        The held-out survey's number.
    n_surveys : int
    labels : ndarray
        Export class number -> label number.
    nc : dict
    device : torch.device
    enc : _Encoder
    z : ndarray, optional
        The test objects' true redshifts, for a network trained with ``z``.

    Returns
    -------
    tuple of ndarray
        (true, predicted) label numbers of the test objects that the survey detected; with
        ``z``: (true, predicted, width) redshifts.
    """
    import torch

    allow = torch.zeros(n_surveys, dtype=torch.bool, device=device)
    allow[survey] = True
    lab = torch.as_tensor(labels, device=device)
    ys, ps, ws = [], [], []
    zt = None if z is None else torch.as_tensor(z, dtype=torch.float32, device=device)
    net.eval()
    with torch.no_grad():
        for b in loader:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            got = one_survey(b, allow, None, int(nc.get("max_points", 400)), random=False)
            if got is None:
                continue
            bb, _ = got
            y = lab[bb["class"].long()]
            ok = y >= 0
            if zt is not None:
                zz = zt[bb["index"].long()]
                ok = ok & torch.isfinite(zz)
            if not ok.any():
                continue
            x, mask, _ = enc(bb, False)
            out = net(x[ok], mask[ok])
            if zt is None:
                ys.append(y[ok].cpu().numpy())
                ps.append(out.argmax(-1).cpu().numpy())
            else:
                zm, zs = net.z_scale
                ys.append(zz[ok].cpu().numpy())
                ps.append(out[:, 0].cpu().numpy() * zs + zm)
                ws.append(np.exp(np.clip(out[:, 1].cpu().numpy(), -7.0, 5.0)) * zs)
    if not ys:
        empty = np.array([], int if zt is None else float)
        return (empty, empty) if zt is None else (empty, empty, empty)
    if zt is None:
        return np.concatenate(ys), np.concatenate(ps)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ws)


def run_surveys_nn(cfg: dict, cmap: BenchClassMap | None = None) -> Path:
    """Run T8 with networks and write its report to ``<run_dir>/T8nn``.

    Parameters
    ----------
    cfg : dict
        Run settings (``surveys`` section for the split; ``surveys_nn`` for the networks and
        the held-out surveys, by default ``surveys``' list).
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    from ..torch_data import make_loader

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    sc, nc = cfg.get("surveys") or {}, cfg.get("surveys_nn") or {}
    dev = _device(nc)
    ex = survey_export(cfg, cmap)
    zs_ = None
    if bool(nc.get("redshift", True)):
        from .survey_transfer import survey_features

        feats = pd.read_parquet(survey_features(cfg, cmap),
                                columns=["MODEL", "SNID", "SIM_REDSHIFT_CMB"])  # fmt: skip
        zs_ = survey_redshifts(ex, feats)
    mem = nc.get("in_memory", "cuda") if dev.type == "cuda" else True
    loaders = {
        "train": make_loader(
            ex, "train", batch_size=int(nc.get("batch_size", 256)), in_memory=mem, seed=0
        ),  # fmt: skip
        "val": make_loader(ex, "val", batch_size=512, in_memory=mem),
        "test": make_loader(ex, "test", batch_size=512, in_memory=mem),
    }
    surveys = [str(s).upper() for s in loaders["train"].dataset.surveys]
    n_s = len(surveys)
    rand = np.array([s.startswith("MU") for s in surveys])
    base = str(sc.get("base", "LSST")).upper()
    wanted = nc.get("held_out") or sc.get("held_out", [])
    held_out = [s.upper() for s in wanted if s.upper() in surveys]
    models = json.loads((ex / "manifest.json").read_text())["class_map"]["labels"]
    groups = cmap.group_of("elynx")
    enc = _Encoder(ex, dev)
    rows, counts = [], []
    steps = Steps(
        "T8nn",
        len(nc.get("levels", ["fine", "broad"]))
        * len(nc.get("models", ["gru"]))
        * len(nc.get("seeds", [0, 1, 2])),
    )
    for level in nc.get("levels", ["fine", "broad"]):
        names = sorted(models) if level == "fine" else sorted({groups.get(m, "") for m in models}
                                                               - {""})  # fmt: skip
        tab = np.array([names.index(m if level == "fine" else groups.get(m, ""))
                        if (m if level == "fine" else groups.get(m, "")) in names else -1
                        for m in models])  # fmt: skip
        for kind in nc.get("models", ["gru"]):
            for seed in [int(s) for s in nc.get("seeds", [0, 1, 2])]:
                steps(f"{level} {kind} seed {seed}")
                fixed: dict[str, Any] = {}
                fixed_z: dict[str, Any] = {}
                do_z = zs_ is not None and level == "fine"
                for held in held_out:
                    x = surveys.index(held)
                    at_x = np.arange(n_s) == x
                    sets = {
                        "a": np.array([s == base for s in surveys]),
                        "b": ~rand & ~at_x,
                        "c": rand,
                    }
                    sets["d"] = sets["b"] | sets["c"]
                    sets["self"] = at_x
                    for name, allowed in sets.items():
                        if not allowed.any():
                            continue
                        if name in ("a", "c") and name in fixed:
                            net = fixed[name]
                        else:
                            net = train_survey_classifier(ex, allowed, tab, len(names), kind,
                                                          seed, nc, dev, enc, loaders)  # fmt: skip
                            if name in ("a", "c"):
                                fixed[name] = net
                        yt, yp = test_survey_classifier(net, loaders["test"], x, n_s, tab, nc,
                                                        dev, enc)  # fmt: skip
                        if len(yt) < 20:
                            continue
                        if (
                            seed == int(nc.get("seeds", [0])[0])
                            and level == "fine"
                            and name == "a"
                            and kind == nc.get("models", ["gru"])[0]
                        ):
                            counts.append({"survey": held, "test_objects": len(yt)})
                        sc_ = scores(np.array(names)[yt], np.array(names)[yp])
                        if do_z and zs_ is not None:
                            if name in ("a", "c") and name in fixed_z:
                                nz = fixed_z[name]
                            else:
                                nz = train_survey_classifier(ex, allowed, tab, len(names), kind,
                                                             seed, nc, dev, enc, loaders,
                                                             z=zs_)  # fmt: skip
                                if name in ("a", "c"):
                                    fixed_z[name] = nz
                            zt_, zp_, zw_ = test_survey_classifier(
                                nz, loaders["test"], x, n_s, tab, nc, dev, enc, z=zs_["test"]
                            )
                            mz = metrics(zt_, zp_, "z")
                            mz.update(calibration(zt_, zp_, zw_, nz.z_scale[1]))
                            sc_.update({f"z_{k}": v for k, v in mz.items() if k != "n"})
                        rows.append({"level": level, "model": kind, "held_out": held,
                                     "train": name, "seed": seed, **sc_})  # fmt: skip
                    logger.info("T8nn %s %s seed %d %s done", level, kind, seed, held)
    return write_surveys_report(cfg, rows, counts)


def write_surveys_report(cfg: dict, rows: list[dict], counts: list[dict]) -> Path:
    """Write the T8nn report.

    Parameters
    ----------
    cfg : dict
    rows : list of dict
        One row per (level, model, held-out survey, training set, seed).
    counts : list of dict
        Test objects per held-out survey.

    Returns
    -------
    Path
        The report file.
    """
    res = pd.DataFrame(rows)
    keys = ["level", "model", "held_out", "train"]
    num = [c for c in res if c not in keys and c != "seed"]
    summ = res.groupby(keys)[num].agg(["mean", "std"])
    summ.columns = ["_".join(map(str, c)) for c in summ.columns]
    summ = summ.reset_index()
    rep = Report(Path(cfg["run_dir"]) / "T8nn", "T8 with networks: survey transfer", cfg)
    rep.section(
        "How to read this",
        "As T8, with T4's networks: balanced accuracy on a real survey the network never saw "
        "(`held_out`), trained on `a` LSST only, `b` the other real surveys, `c` the randomized "
        "surveys, `d` b + c, or `self` the held-out survey (the best case). During training each "
        "object is shown through one of the training set's surveys at a time, drawn at random. "
        "The test objects are T8's (first seed). Means over seeds. Redshift (fine level only): "
        "a second network per training set estimates redshift and its uncertainty; `z_nmad` is "
        "the NMAD of dz / (1 + z), `z_outliers` the share with |dz| / (1 + z) > 0.15, "
        "`z_cover68` the share of true values within the stated 1-sigma width (0.68 if honest).",
    )
    for (level, kind), t in summ.groupby(["level", "model"]):
        rep.section(f"Balanced accuracy, {level} labels, {kind}")
        rep.table(t.pivot_table(index="held_out", columns="train",
                                values="balanced_accuracy_mean"))  # fmt: skip
    for kind, t in summ[summ["level"] == "fine"].groupby("model"):
        z_tables = [
            ("z_nmad", "Redshift scatter (NMAD of dz / (1 + z))"),
            ("z_outliers", "Redshift outlier share"),
            ("z_cover68", "Redshift 1-sigma coverage (0.68 if honest)"),
        ]
        for col, title in z_tables:
            if f"{col}_mean" in t:
                rep.section(f"{title}, {kind!s}")
                rep.table(t.pivot_table(index="held_out", columns="train",
                                        values=f"{col}_mean"))  # fmt: skip
    if counts:
        rep.section("Test objects per held-out survey")
        rep.table(pd.DataFrame(counts).set_index("survey"))
    rep.add_numbers("runs", rows)
    rep.add_numbers("test_counts", counts)
    path = rep.write()
    logger.info("T8nn report: %s", path)
    return path
