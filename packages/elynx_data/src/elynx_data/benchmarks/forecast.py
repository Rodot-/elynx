"""T7 (issue #86): forecasting and early classification, elynx to ELAsTiCC.

- **Data:** the same exports as T6 (the T3 subsample of each side; train 70%, val 10%, test
  20% per class; LSST points only, with each point's detection flag; times counted from the first
  detection). Light curves are cut at 3, 5, 10, 20 and 30 days after the first detection: the
  model sees every point up to the cut, non-detections included, as an alert broker would.
- **Forecasting:** predict the flux of the points in the 30 days after the cut. At most
  ``test_per_class`` test objects per class are scored. Scores as T6 (``nll``, ``cover68``,
  ``z_std``, ``abs_err``), per cut and per horizon (0-3, 3-7, 7-14 and 14-30 days ahead), twice:
  at the detected points only (``scored`` = ``detected``) and at every point (``all``), so that
  predicting a fade below the detection limit also counts.

  - ``last``: the last point of the same band (or of the nearest band in wavelength), with its
    error. No training.
  - ``trend``: a weighted straight line through the last three points of the same (or nearest)
    band, extended forward, with the line's own uncertainty. No training.
  - ``gp``: T6's Gaussian process fit to the points before the cut, extended forward.
  - ``gp_shared``: the same with T6's shared time scale (median of fits on the training side).
  - ``gru``: a GRU (2 x 64, as T4) reading the points before the cut, with two heads: class
    probabilities, and the mean and width of the flux at any later time and band. Trained on
    curves cut at random times (0-45 days, or not cut) with both losses.

- **Early classification:** classify each test object from its points up to each cut (and from
  the whole curve); scores as T3 and T4 (balanced accuracy, macro F1), at the 21 shared classes
  (``fine``) and the 11 groups (``broad``).

  - ``gru``: the two-headed GRU above.
  - ``gru_full``: the same network trained on whole light curves only (as T4), to show what
    training on cut curves adds.

- **Runs:** ``elynx`` (trained and tested on elynx), ``transfer`` (trained on elynx, tested on
  ELAsTiCC) and ``upper`` (trained and tested on ELAsTiCC). Models without training have the same
  ``transfer`` and ``upper`` numbers.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import scores
from .interpolate import (
    POINTS,
    _groups,
    _np_bands,
    _pool_init,
    band_wavelengths,
    fit_gp,
    load_objects,
    predict_gp,
    score,
    shared_time_scale,
)
from .progress import Steps
from .report import Report
from .sequence import SIDES, _label_table, _names, make_exports

logger = logging.getLogger(__name__)

CUTS = (3.0, 5.0, 10.0, 20.0, 30.0)
HORIZON = 30.0
HORIZON_BINS = ((0.0, 3.0), (3.0, 7.0), (7.0, 14.0), (14.0, 30.0))
TRAIN_CUT_MAX = 45.0  # training cuts are drawn from 0 to this many days
FULL_SHARE = 0.2  # share of training curves left whole


# ------------------------------------------------------------------------------------ cuts


def cut_masks(obj: dict, cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Visible points (up to the cut) and forecast targets (every point within 30 days after).

    Parameters
    ----------
    obj : dict
        An object from :func:`~elynx_data.benchmarks.interpolate.load_objects`.
    cut : float
        Days after the first detection; ``inf`` keeps the whole curve.

    Returns
    -------
    (visible, targets)
        Boolean arrays over the object's points.
    """
    t = obj["t"]
    vis = t <= cut
    tgt = (t > cut) & (t <= cut + HORIZON)
    return vis, tgt


def forecast_sets(objs: list[dict], cut: float) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Visible points and targets of every object at one cut (None where nothing is scored).

    Parameters
    ----------
    objs : list of dict
    cut : float

    Returns
    -------
    list
        (visible, targets) per object, or None when the object has no detection before the cut
        or no point to forecast.
    """
    out: list[tuple[np.ndarray, np.ndarray] | None] = []
    for o in objs:
        vis, tgt = cut_masks(o, cut)
        out.append((vis, tgt) if (vis & o["det"]).any() and tgt.any() else None)
    return out


# ------------------------------------------------------------------------------- baselines


def _source_band(obj: dict, vis: np.ndarray, band: int, pivot: np.ndarray) -> int:
    """The band itself if it has visible points, otherwise the nearest visible band."""
    vb = np.unique(obj["band"][vis])
    if band in vb:
        return int(band)
    lw = np.log(pivot[vb])
    return int(vb[np.argmin(np.abs(lw - np.log(pivot[band])))])


def predict_simple(
    obj: dict, vis: np.ndarray, tgt: np.ndarray, pivot: np.ndarray, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """``last`` value or straight-line ``trend`` forecasts at the target points.

    Parameters
    ----------
    obj : dict
    vis, tgt : numpy.ndarray
        Boolean, the visible points and the targets.
    pivot : numpy.ndarray
        Pivot wavelength of each band index.
    kind : {"last", "trend"}

    Returns
    -------
    (mean, variance) at the target points.
    """
    tq, bq = obj["t"][tgt], obj["band"][tgt]
    mu, var = np.zeros(len(tq)), np.zeros(len(tq))
    for b in np.unique(bq):
        sel = bq == b
        m = vis & (obj["band"] == _source_band(obj, vis, int(b), pivot))
        t, f, e = obj["t"][m], obj["f"][m], obj["e"][m]
        if kind == "last" or len(t) < 2:
            mu[sel], var[sel] = f[-1], e[-1] ** 2
            continue
        t, f, e = t[-3:], f[-3:], e[-3:]
        w = 1.0 / np.maximum(e, 1e-6) ** 2
        a = np.column_stack([np.ones(len(t)), t - t[-1]])
        cov = np.linalg.pinv(a.T @ (a * w[:, None]))
        coef = cov @ (a.T @ (w * f))
        q = np.column_stack([np.ones(int(sel.sum())), tq[sel] - t[-1]])
        mu[sel] = q @ coef
        var[sel] = np.einsum("ij,jk,ik->i", q, cov, q)
    return mu, np.clip(var, 1e-12, None)


def _gp_forecast_one(args: tuple) -> tuple[np.ndarray, np.ndarray]:
    obj, vis, tgt, pivot, lt = args
    fit = fit_gp(obj, vis, pivot, lt)
    return predict_gp(fit, np.column_stack([obj["t"][tgt], pivot[obj["band"][tgt]]]))


def run_gp_forecast(
    objs: list[dict],
    sets: list[tuple[np.ndarray, np.ndarray] | None],
    pivot: np.ndarray,
    lt: float | None,
    jobs: int,
) -> list[Any]:
    """GP forecasts for every object with targets (parallel).

    Parameters
    ----------
    objs : list of dict
    sets : list
        (visible, targets) per object from :func:`forecast_sets`, or None.
    pivot : numpy.ndarray
        Pivot wavelength of each band index.
    lt : float or None
        Fixed time length scale in days (``gp_shared``), or None to fit it per object.
    jobs : int
        Worker processes.

    Returns
    -------
    list
        (mean, variance) at the targets per object, or None where ``sets`` is None.
    """
    todo = [i for i, s in enumerate(sets) if s is not None]
    out: list[Any] = [None] * len(objs)
    with ProcessPoolExecutor(jobs, initializer=_pool_init) as ex:
        args = [(objs[i], *sets[i], pivot, lt) for i in todo]  # type: ignore[misc]
        for i, r in zip(todo, ex.map(_gp_forecast_one, args, chunksize=16), strict=True):
            out[i] = r
    return out


# ------------------------------------------------------------------------------------- GRU


def build_forecaster(n_band: int, n_cls: int, width: int = 64) -> Any:
    """The two-headed GRU: class logits and the flux at later times.

    Parameters
    ----------
    n_band : int
        Band features per point.
    n_cls : int
        Classes.
    width : int, default 64

    Returns
    -------
    torch.nn.Module
        Called as ``net(x, mask, qry)`` with x [B, L, 5 + n_band] (the visible points, in time
        order, padded at the end), mask [B, L] and qry [B, Q, 2 + n_band] (time after the cut,
        time and band of the points to forecast) or None; returns logits [B, n_cls] and, with
        ``qry``, mean and log standard deviation [B, Q] in units of the object's scale.
    """
    import torch
    from torch import nn

    w = width

    class Forecaster(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inp = nn.Linear(5 + n_band, w)
            self.gru = nn.GRU(w, w, num_layers=2, batch_first=True, dropout=0.1)
            self.cls = nn.Sequential(nn.Linear(3 * w, w), nn.ReLU(), nn.Linear(w, n_cls))
            self.dec = nn.Sequential(
                nn.Linear(3 * w + 2 + n_band, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 2),
            )

        def forward(self, x, mask, qry=None):
            h, _ = self.gru(self.inp(x))
            m = mask[..., None].float()
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
            mx = h.masked_fill(~mask[..., None], -1e4).max(1).values
            last = (mask.long().sum(1) - 1).clamp(min=0)
            lst = h[torch.arange(h.shape[0], device=h.device), last]
            z = torch.cat([mean, mx, lst], dim=-1)
            logits = self.cls(z)
            if qry is None:
                return logits, None, None
            d = self.dec(torch.cat([z[:, None].expand(-1, qry.shape[1], -1), qry], dim=-1))
            return logits, d[..., 0], d[..., 1].clamp(-7, 3)

    return Forecaster()


def _batch(objs, idx, cuts, labels, bandf, device):
    """Pad the visible points and forecast targets of objects ``idx`` cut at ``cuts``."""
    import torch

    rows = []
    for i, c in zip(idx, cuts, strict=True):
        vis, tgt = cut_masks(objs[i], c)
        if not vis.any():
            vis = np.zeros(len(vis), bool)
            vis[0] = True
        rows.append((objs[i], vis, tgt, c))
    nb = bandf.shape[1]
    nrow = len(rows)
    lv = max(int(v.sum()) for _, v, _, _ in rows)
    lq = max(1, max(int(t.sum()) for _, _, t, _ in rows))
    x = np.zeros((nrow, lv, 5 + nb), np.float32)
    xm = np.zeros((nrow, lv), bool)
    qry = np.zeros((nrow, lq, 2 + nb), np.float32)
    y = np.zeros((nrow, lq), np.float32)
    ye = np.ones((nrow, lq), np.float32)
    qm = np.zeros((nrow, lq), bool)
    scale = np.ones(nrow, np.float32)
    for r, (o, v, tg, c) in enumerate(rows):
        dv = v & o["det"]
        s = float(np.max(np.abs(o["f"][dv]))) if dv.any() else float(np.max(np.abs(o["f"][v])))
        s = max(s, 1e-3)
        scale[r] = s
        f, e = o["f"][v], o["e"][v]
        n = len(f)
        x[r, :n, 0] = o["t"][v] / 100.0
        x[r, :n, 1] = f / s
        x[r, :n, 2] = e / s
        x[r, :n, 3] = np.arcsinh(f / np.maximum(e, 1e-3)) / 3.0
        x[r, :n, 4] = np.arcsinh(f / 100.0) / 5.0
        x[r, :n, 5:] = bandf[o["band"][v]]
        xm[r, :n] = True
        nq = int(tg.sum())
        if nq:
            tq = o["t"][tg]
            qry[r, :nq, 0] = (tq - c) / HORIZON  # targets exist only for finite cuts
            qry[r, :nq, 1] = tq / 100.0
            qry[r, :nq, 2:] = bandf[o["band"][tg]]
            y[r, :nq] = o["f"][tg] / s
            ye[r, :nq] = o["e"][tg] / s
            qm[r, :nq] = True
    lab = np.array([labels[objs[i]["label"]] for i in idx], np.int64)
    arrays = dict(x=x, xm=xm, qry=qry, y=y, ye=ye, qm=qm, scale=scale, lab=lab)
    return {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}


def _losses(net, b, weight):
    import torch

    logits, mu, logs = net(b["x"], b["xm"], b["qry"])
    keep = b["lab"] >= 0
    ce = (
        torch.nn.functional.cross_entropy(logits[keep], b["lab"][keep], weight=weight)
        if keep.any()
        else logits.sum() * 0
    )
    var = torch.exp(2 * logs) + b["ye"] ** 2
    nll = 0.5 * (torch.log(2 * math.pi * var) + (b["y"] - mu) ** 2 / var)
    w = b["qm"].float()
    return ce, (nll * w).sum() / w.sum().clamp(min=1), int(w.sum())


def train_forecaster(
    train_objs: list[dict],
    val_objs: list[dict],
    labels: np.ndarray,
    n_cls: int,
    bandf: np.ndarray,
    mode: str,
    seed: int,
    sc: dict,
    device: Any,
) -> Any:
    """Train the two-headed GRU; early stopping on the validation loss.

    Parameters
    ----------
    train_objs, val_objs : list of dict
    labels : numpy.ndarray
        Class index (in the level's names, -1 for none) of each export class.
    n_cls : int
    bandf : numpy.ndarray
        Band features per band index.
    mode : {"cut", "full"}
        ``cut`` trains on curves cut at random times (both heads); ``full`` on whole curves (the
        class head only).
    seed : int
    sc : dict
        ``forecast`` settings (epochs, patience, batch size, learning rate).
    device : torch.device

    Returns
    -------
    torch.nn.Module
    """
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_forecaster(bandf.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc.get("lr", 1e-3)), weight_decay=1e-4)
    bs = int(sc.get("batch_size", 256))
    lab = np.array([labels[o["label"]] for o in train_objs])
    counts = np.bincount(lab[lab >= 0], minlength=n_cls).astype(float)
    weight = torch.as_tensor(
        np.clip(counts.sum() / np.maximum(counts, 1) / n_cls, None, 50), dtype=torch.float32,
        device=device,
    )  # fmt: skip
    use = np.arange(len(train_objs)) if mode == "cut" else np.flatnonzero(lab >= 0)
    val_cuts = [math.inf] + ([*CUTS] if mode == "cut" else [])
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(int(sc.get("epochs", 60))):
        net.train()
        order = rng.permutation(use)
        if mode == "cut":
            cuts = np.where(rng.random(len(order)) < FULL_SHARE, math.inf,
                            rng.uniform(0.0, TRAIN_CUT_MAX, len(order)))  # fmt: skip
        else:
            cuts = np.full(len(order), math.inf)
        for k in range(0, len(order), bs):
            b = _batch(train_objs, order[k : k + bs], cuts[k : k + bs], labels, bandf, device)
            ce, nll, _ = _losses(net, b, weight)
            loss = ce + nll if mode == "cut" else ce
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        tot = 0.0
        with torch.no_grad():
            for c in val_cuts:
                ce_sum, nll_sum, n_obj, n_pts = 0.0, 0.0, 0, 0
                for k in range(0, len(val_objs), 1024):
                    idx = list(range(k, min(k + 1024, len(val_objs))))
                    b = _batch(val_objs, idx, [c] * len(idx), labels, bandf, device)
                    ce, nll, npts = _losses(net, b, weight)
                    nk = int((b["lab"] >= 0).sum())
                    ce_sum += float(ce) * nk
                    nll_sum += float(nll) * npts
                    n_obj += nk
                    n_pts += npts
                tot += ce_sum / max(n_obj, 1)
                if mode == "cut" and n_pts:
                    tot += nll_sum / n_pts
        logger.info("T7 gru %s seed %d epoch %d val loss %.4f", mode, seed, epoch, tot)
        if tot < best - 1e-4:
            best, bad = tot, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(sc.get("patience", 6)):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net


def predict_classes(net, objs, labels, cut, bandf, device) -> tuple[np.ndarray, np.ndarray]:
    """True and predicted class indices of the objects with a label, from points up to ``cut``.

    Returns
    -------
    (true, predicted)
    """
    import torch

    idx = [i for i, o in enumerate(objs) if labels[o["label"]] >= 0]
    ys, ps = [], []
    net.eval()
    with torch.no_grad():
        for k in range(0, len(idx), 1024):
            sub = idx[k : k + 1024]
            b = _batch(objs, sub, [cut] * len(sub), labels, bandf, device)
            logits, _, _ = net(b["x"], b["xm"])
            ys.append(b["lab"].cpu().numpy())
            ps.append(logits.argmax(-1).cpu().numpy())
    if not ys:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(ys), np.concatenate(ps)


def predict_forecast(net, objs, sets, cut, labels, bandf, device):
    """GRU forecast mean and variance (flux units) at the targets of each object."""
    import torch

    idx = [i for i, s in enumerate(sets) if s is not None]
    out: list[Any] = [None] * len(objs)
    net.eval()
    with torch.no_grad():
        for k in range(0, len(idx), 1024):
            sub = idx[k : k + 1024]
            b = _batch(objs, sub, [cut] * len(sub), labels, bandf, device)
            _, mu, logs = net(b["x"], b["xm"], b["qry"])
            s = b["scale"][:, None]
            mu, var = (mu * s).cpu().numpy(), (torch.exp(2 * logs) * s * s).cpu().numpy()
            for r, i in enumerate(sub):
                nq = int(sets[i][1].sum())
                out[i] = (mu[r, :nq].astype(float), var[r, :nq].astype(float))
    return out


# --------------------------------------------------------------------------------- scoring


def score_forecasts(
    objs: list[dict],
    per_cut: dict[float, tuple[list, list]],
    groups: dict[int, str] | None,
) -> list[dict]:
    """Forecast scores per cut (all horizons) and per horizon (all cuts together).

    Parameters
    ----------
    objs : list of dict
    per_cut : dict
        Cut -> (sets from :func:`forecast_sets`, predictions at the targets).
    groups : dict, optional
        Export class index -> class group (as T6).

    Returns
    -------
    list of dict
        Rows with ``cut``, ``horizon``, ``scored`` (``detected`` or ``all`` points), ``objects``
        (``all`` or ``shared``) and T6's scores.
    """
    rows: list[dict] = []

    def keep(df: pd.DataFrame, cut: str, horizon: str, pts: str) -> None:
        for which in ("all", "shared"):
            hit = df[df["group"] == which] if not df.empty else df
            if len(hit):
                rows.append({"cut": cut, "horizon": horizon, "scored": pts, "objects": which,
                             **hit.iloc[0].drop("group").to_dict()})  # fmt: skip

    for cut, (sets, preds) in per_cut.items():
        tg = [None if s is None else s[1] for s in sets]
        for pts in POINTS:
            keep(score(objs, tg, preds, groups, pts), f"{cut:g}", "all", pts)
    for lo, hi in HORIZON_BINS:
        o_all: list[dict] = []
        h_all: list[Any] = []
        p_all: list[Any] = []
        for cut, (sets, preds) in per_cut.items():
            for o, s, p in zip(objs, sets, preds, strict=True):
                if s is None or p is None:
                    continue
                dt = o["t"][s[1]] - cut
                sel = (dt > lo) & (dt <= hi)
                if not sel.any():
                    continue
                h = s[1].copy()
                h[np.flatnonzero(s[1])[~sel]] = False
                o_all.append(o)
                h_all.append(h)
                p_all.append((p[0][sel], p[1][sel]))
        if o_all:
            for pts in POINTS:
                keep(score(o_all, h_all, p_all, groups, pts), "all", f"{lo:g}-{hi:g}", pts)
    return rows


# ------------------------------------------------------------------------------------- run


def run_forecast(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T7 and write its report to ``<run_dir>/T7``.

    Parameters
    ----------
    cfg : dict
        Run settings (``forecast`` section).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    import torch

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    sc = cfg.get("forecast") or {}
    jobs = int(sc.get("jobs", 16))
    models = list(sc.get("models", ["last", "trend", "gp", "gp_shared", "gru", "gru_full"]))
    levels = list(sc.get("levels", ["fine", "broad"]))
    cuts = [float(c) for c in sc.get("cuts", CUTS)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and sc.get("gpu_memory_gb"):
        frac = (
            float(sc["gpu_memory_gb"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.cuda.set_per_process_memory_fraction(min(frac, 1.0))
    ex = make_exports(cfg, paths, folder_name="exports_t6",
                      points=["time", "flux", "flux_err", "band", "detected"],
                      truth_sides=("elynx",))  # fmt: skip
    per_class = sc.get("test_per_class", 300)
    test_all = {s: load_objects(ex[s], "test") for s in SIDES}
    test = {s: load_objects(ex[s], "test", per_class, 0) for s in SIDES}
    groups = {s: _groups(ex[s], s, cmap) for s in SIDES}
    pivot = {s: band_wavelengths(ex[s]) for s in SIDES}
    bandf = {s: _np_bands(pivot[s]) for s in SIDES}
    sets = {(s, c): forecast_sets(test[s], c) for s in SIDES for c in cuts}
    rows: list[dict] = []

    def add_forecast(model, run, seed, side, preds_by_cut):
        per_cut = {c: (sets[(side, c)], preds_by_cut[c]) for c in cuts}
        for r in score_forecasts(test[side], per_cut, groups[side]):
            rows.append({"task": "forecast", "model": model, "run": run, "seed": seed, **r})

    def runs_for(train_side):
        return [("elynx", "elynx"), ("transfer", "elasticc")] if train_side == "elynx" else [
            ("upper", "elasticc")]  # fmt: skip

    for m in ("last", "trend", "gp"):
        if m not in models:
            continue
        for s in SIDES:
            logger.info("T7 %s: %s (%d objects)", m, s, len(test[s]))
            preds = {}
            for c in cuts:
                st = sets[(s, c)]
                if m == "gp":
                    preds[c] = run_gp_forecast(test[s], st, pivot[s][0], None, jobs)
                else:
                    preds[c] = [None if x is None else
                                predict_simple(o, x[0], x[1], pivot[s][0], m)
                                for o, x in zip(test[s], st, strict=True)]  # fmt: skip
            for rn in ["elynx"] if s == "elynx" else ["transfer", "upper"]:
                add_forecast(m, rn, 0, s, preds)
    train_cache: dict[str, list[dict]] = {}
    val_cache: dict[str, list[dict]] = {}

    def train_objs(side):
        if side not in train_cache:
            train_cache[side] = load_objects(ex[side], "train", sc.get("train_per_class"), 0)
        return train_cache[side]

    def val_objs(side):
        if side not in val_cache:
            val_cache[side] = load_objects(ex[side], "val", sc.get("val_per_class"), 0)
        return val_cache[side]

    if "gp_shared" in models:
        for side in SIDES:
            lt = shared_time_scale(train_objs(side), pivot[side][0], jobs)
            logger.info("T7 gp_shared: %s time scale %.1f d", side, lt)
            for rn, ts in runs_for(side):
                preds = {c: run_gp_forecast(test[ts], sets[(ts, c)], pivot[ts][0], lt, jobs)
                         for c in cuts}  # fmt: skip
                add_forecast("gp_shared", rn, 0, ts, preds)
    steps = Steps("T7")
    for gm, mode in (("gru", "cut"), ("gru_full", "full")):
        if gm not in models:
            continue
        for level in levels:
            names = _names(cmap, level)
            lab = {s: _label_table(ex[s], s, level, cmap, names) for s in SIDES}
            for side in SIDES:
                for seed in [int(x) for x in sc.get("seeds", [0, 1, 2])]:
                    steps(f"{gm} {level} {side} seed {seed}")
                    net = train_forecaster(
                        train_objs(side),
                        val_objs(side),
                        lab[side],
                        len(names),
                        bandf[side],
                        mode,
                        seed,
                        sc,
                        dev,
                    )
                    for rn, ts in runs_for(side):
                        for c in [*cuts, math.inf]:
                            yt, yp = predict_classes(net, test_all[ts], lab[ts], c, bandf[ts], dev)
                            if len(yt):
                                rows.append({"task": "classify", "model": gm, "level": level,
                                             "run": rn, "seed": seed, "cut": f"{c:g}",
                                             "n_objects": len(yt),
                                             **scores(np.array(names)[yt],
                                                      np.array(names)[yp])})  # fmt: skip
                        if mode == "cut" and level == levels[0]:
                            preds = {c: predict_forecast(net, test[ts], sets[(ts, c)], c,
                                                         lab[ts], bandf[ts], dev)
                                     for c in cuts}  # fmt: skip
                            add_forecast("gru", rn, seed, ts, preds)
                    del net
    n_classes = {lv: len(_names(cmap, lv)) for lv in levels}
    return write_report(cfg, rows, n_classes)


def write_report(cfg: dict, rows: list[dict], n_classes: dict[str, int]) -> Path:
    """Write T7's report.

    Parameters
    ----------
    cfg : dict
    rows : list of dict
        Forecast rows (``task`` = ``forecast``) and classification rows (``classify``), one per
        model, run, seed and cut.
    n_classes : dict
        Level -> number of classes (guessing scores 1 / n in balanced accuracy).

    Returns
    -------
    Path
    """
    res = pd.DataFrame(rows)
    rep = Report(Path(cfg["run_dir"]) / "T7", "T7: forecasting and early classification", cfg)
    rep.section(
        "How to read this",
        "Light curves are cut 3, 5, 10, 20 and 30 days after the first detection. Forecasting: "
        "the points of the next 30 days are predicted from the points before the cut, scored "
        "at the detected points (main tables) and at every point, non-detections included "
        "(`all points` tables, column `scored`); "
        "lower `nll` is better (negative log-likelihood per point, in units of the point's "
        "error), `cover68` should be 0.68. Early classification: the class from the points "
        "before the cut (`inf`: the whole curve). Runs: `elynx` (trained and tested on elynx), "
        "`transfer` (trained on elynx, tested on ELAsTiCC), `upper` (trained and tested on "
        "ELAsTiCC). Means over seeds (the GRUs); other models are run once. Forecast tables use "
        "only objects of class groups both sides have (`shared`).",
    )
    fc = res[res["task"] == "forecast"].dropna(axis=1, how="all")
    if not fc.empty:
        if "scored" not in fc:
            fc = fc.assign(scored="detected")
        keys = ["scored", "objects", "cut", "horizon", "model", "run"]
        num = fc.drop(columns=["task", "seed"]).groupby(keys).agg(["mean", "std"])
        num.columns = ["_".join(map(str, c)) for c in num.columns]
        num = num.reset_index()
        shared = num[num["objects"] == "shared"] if (num["objects"] == "shared").any() else num
        sh = shared[shared["scored"] == "detected"]
        sa = shared[shared["scored"] == "all"]
        by_cut = sh[sh["horizon"] == "all"].pivot_table(
            index=["model", "run"], columns="cut", values="nll_mean"
        )
        by_cut = by_cut[sorted(by_cut.columns, key=lambda c: float(str(c)))]
        by_h = sh[sh["cut"] == "all"].pivot_table(
            index=["model", "run"], columns="horizon", values="nll_mean"
        )
        by_h = by_h[sorted(by_h.columns, key=lambda h: float(str(h).split("-")[0]))]
        cov = sh[sh["cut"] == "all"].pivot_table(
            index=["model", "run"], columns="horizon", values="cover68_mean"
        )
        cov = cov[by_h.columns]
        rep.section("Forecast negative log-likelihood by cut, detected points")
        rep.table(by_cut.reset_index().set_index("model"))
        rep.section("Forecast negative log-likelihood by days ahead (all cuts), detected points")
        rep.table(by_h.reset_index().set_index("model"))
        rep.section("Forecast share inside the 68% interval by days ahead, detected points")
        rep.table(cov.reset_index().set_index("model"))
        if not sa.empty:
            for metric, title in (("nll", "negative log-likelihood"),
                                  ("cover68", "share inside the 68% interval")):  # fmt: skip
                for col, what in (("cut", "horizon"), ("horizon", "cut")):
                    t = sa[sa[what] == "all"].pivot_table(
                        index=["model", "run"], columns=col, values=f"{metric}_mean"
                    )
                    t = t[sorted(t.columns, key=lambda c: float(str(c).split("-")[0]))]
                    label = "cut" if col == "cut" else "days ahead (all cuts)"
                    rep.section(f"Forecast {title} by {label}, all points")
                    rep.table(t.reset_index().set_index("model"))
        rep.section("All forecast scores")
        rep.table(num.set_index("scored"))
    cl = res[res["task"] == "classify"].dropna(axis=1, how="all") if "task" in res else res
    if not cl.empty:
        keys = ["level", "model", "run", "cut"]
        num = cl.drop(columns=["task", "seed"]).groupby(keys).agg(["mean", "std"])
        num.columns = ["_".join(map(str, c)) for c in num.columns]
        num = num.reset_index()
        order = sorted(num["cut"].unique(), key=lambda c: float(str(c)))
        for metric in ("macro_f1", "balanced_accuracy"):
            tab = num.pivot_table(index=["level", "model", "run"], columns="cut",
                                  values=f"{metric}_mean")[order]  # fmt: skip
            rep.section(f"Early classification: {metric.replace('_', ' ')} by cut")
            rep.table(tab.reset_index().set_index("level"))
        ba = num.pivot_table(index=["level", "model", "cut"], columns="run",
                             values="balanced_accuracy_mean")  # fmt: skip
        if {"transfer", "upper"} <= set(ba.columns):
            guess = np.array([1.0 / n_classes[lv] for lv in ba.index.get_level_values("level")])
            gap = ((ba["transfer"] - guess) / (ba["upper"] - guess)).rename("gap_closed")
            gt = gap.reset_index().pivot_table(index=["level", "model"], columns="cut",
                                               values="gap_closed")[order]  # fmt: skip
            rep.section(
                "Early classification: gap closed by cut",
                "(transfer - guess) / (upper - guess) in balanced accuracy, as T3 and T4.",
            )
            rep.table(gt.reset_index().set_index("level"))
        rep.section("All classification scores")
        rep.table(num.set_index("level"))
    rep.add_numbers("runs", rows)
    path = rep.write()
    logger.info("T7 report: %s", path)
    return path
