"""T6 (issue #85): fill in hidden light-curve points (interpolation), elynx to ELAsTiCC.

- **Data:** the T3 subsample of each side, exported as for T4 (same splits: train 70%, val 10%,
  test 20% per class), LSST points only, with each point's detection flag; elynx's export also
  has the noiseless flux. At most ``test_per_class`` test objects per class are scored.
- **Hiding points:** two tasks, with the same hidden points for every model (fixed seed):
  ``points`` hides 20% of each object's detected points and 20% of its non-detections at random
  (objects with at least 5 detections); ``band`` hides every point of one band that has at least
  2 detections (objects with at least 2 such bands). The rest of the light curve is what the
  model sees. Scored twice: at the hidden *detected* points only (``scored`` = ``detected``), and
  at every hidden point, non-detections included (``all``), which also rewards predicting that a
  source is too faint to detect.
- **Models:**

  - ``linear``: straight lines between the neighbouring points of the same band (for a hidden
    band: the nearest band in wavelength, with no colour change); the error is that of the
    neighbouring points. No training.
  - ``gp``: Gaussian process in time and wavelength with a Matérn 3/2 kernel, as AVOCADO
    (Boone 2019): wavelength length scale fixed at 6000 Å, amplitude and time length scale fit
    to each object's visible points. No training: the reference.
  - ``gp_shared``: the same, with the time length scale fixed at the median of per-object fits
    on the training side's train split (only the amplitude is fit per object), so it can transfer.
  - ``np``: an attentive conditional neural process (point encoder 3 x 128, cross-attention from
    the hidden points to the visible ones, decoder 3 x 128; about 200,000 parameters), trained
    on the training side with random hiding of both kinds; early stopping on the validation
    split's likelihood. Its loss uses every hidden point, non-detections included.

- **Scores** (against the observed, noisy value, as ELAsTiCC has no noiseless flux): ``z`` =
  (predicted - observed) / sqrt(predicted variance + observed error²), which should have spread
  1; ``z_std`` and its robust version ``z_nmad``; ``cover68``, the share with ``|z| < 1``
  (0.68 if the errors are right); ``nll``, the mean negative log-likelihood of the observed
  value in units of its error (so it does not depend on the flux scale); ``abs_err``, the
  median ``|predicted - observed| / observed error``. On elynx, ``truth_*`` scores compare with the
  noiseless flux, using only the predicted variance.
- **Runs:** ``elynx`` (trained and tested on elynx), ``transfer`` (trained on elynx, tested on
  ELAsTiCC) and ``upper`` (trained and tested on ELAsTiCC). For ``linear`` and ``gp`` there is no
  training, so ``transfer`` and ``upper`` are the same numbers.
"""

from __future__ import annotations

import json
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .progress import Steps
from .report import Report
from .sequence import SIDES, make_exports

logger = logging.getLogger(__name__)

TASKS = ("points", "band")
POINTS = ("detected", "all")  # which hidden points are scored
LAMBDA_SCALE = 6000.0  # Angstrom, fixed wavelength length scale (AVOCADO)
NP_SEED_OFFSET = 1000


# ------------------------------------------------------------------------------------ data


def load_objects(
    export_dir: Path, split: str, per_class: int | None = None, seed: int = 0
) -> list[dict]:
    """Read one split of an export as a list of objects (numpy arrays).

    Parameters
    ----------
    export_dir : Path
    split : {"train", "val", "test"}
    per_class : int, optional
        Keep at most this many objects per class (random, seeded).
    seed : int

    Returns
    -------
    list of dict
        Each with ``t``, ``f``, ``e``, ``band``, ``det`` and, if exported, ``true``, plus
        ``label`` (the export's class index).
    """
    from ..torch_data import make_loader

    loader = make_loader(export_dir, split, batch_size=1024, in_memory=True, shuffle=False)
    objs = []
    for b in loader:
        mask = b["mask"].bool().numpy()
        cols = {
            "t": b["time"].double().numpy(),
            "f": b["flux"].double().numpy(),
            "e": b["flux_err"].double().numpy(),
            "band": b["band"].long().numpy(),
            "det": b["detected"].bool().numpy(),
        }
        if "true_flux" in b:
            cols["true"] = b["true_flux"].double().numpy()
        lab = b["class"].long().numpy()
        for i in range(mask.shape[0]):
            m = mask[i]
            o = {k: v[i][m] for k, v in cols.items()}
            o["label"] = int(lab[i])
            objs.append(o)
    if per_class:
        rng = np.random.default_rng(seed)
        by: dict[int, list[int]] = {}
        for i, o in enumerate(objs):
            by.setdefault(o["label"], []).append(i)
        keep: list[int] = []
        for idx in by.values():
            keep += list(rng.permutation(idx)[:per_class]) if len(idx) > per_class else idx
        objs = [objs[i] for i in sorted(keep)]
    return objs


def band_wavelengths(export_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Pivot wavelength (Angstrom) and relative width of each band index of an export."""
    from ..encodings import band_table
    from ..torch_data import make_loader

    loader = make_loader(export_dir, "val", batch_size=8)
    table, _, names = band_table(loader, standardize=False)
    arr = np.asarray(table, dtype=float)
    pivot = 10 ** arr[:, names.index("log10_pivot_A")]
    width = arr[:, names.index("width_over_pivot")]
    return np.nan_to_num(pivot, nan=6000.0), np.nan_to_num(width)


def hide(obj: dict, task: str, rng: np.random.Generator) -> np.ndarray | None:
    """Choose the points to hide (boolean array), or None if the object is not usable.

    Parameters
    ----------
    obj : dict
    task : {"points", "band"}
    rng : numpy.random.Generator

    Returns
    -------
    numpy.ndarray or None
    """
    det = obj["det"]
    n = len(det)
    if task == "points":
        idx = np.flatnonzero(det)
        if len(idx) < 5:
            return None
        k = max(1, int(round(0.2 * len(idx))))
        out = np.zeros(n, bool)
        out[rng.choice(idx, k, replace=False)] = True
        nd = np.flatnonzero(~det)
        kn = int(round(0.2 * len(nd)))
        if kn:
            out[rng.choice(nd, kn, replace=False)] = True
        return out
    bands, counts = np.unique(obj["band"][det], return_counts=True)
    good = bands[counts >= 2]
    if len(good) < 2:
        return None
    b = rng.choice(good)
    return obj["band"] == b


def hidden_sets(objs: list[dict], task: str, seed: int) -> list[np.ndarray | None]:
    """The hidden points of every object for one task (the same for every model).

    Parameters
    ----------
    objs : list of dict
    task : {"points", "band"}
    seed : int

    Returns
    -------
    list
        Boolean array per object, or None where the object is not usable.
    """
    out = []
    for i, o in enumerate(objs):
        rng = np.random.default_rng([seed, i, TASKS.index(task)])
        out.append(hide(o, task, rng))
    return out


# ---------------------------------------------------------------------------------- models


def predict_linear(obj: dict, hid: np.ndarray, pivot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Straight lines between neighbouring visible points of the same (or nearest) band.

    Parameters
    ----------
    obj : dict
    hid : numpy.ndarray
        Boolean, the hidden points.
    pivot : numpy.ndarray
        Pivot wavelength of each band index.

    Returns
    -------
    (mean, variance) at the hidden points.
    """
    vis = ~hid
    tq, bq = obj["t"][hid], obj["band"][hid]
    mu, var = np.zeros(len(tq)), np.zeros(len(tq))
    vis_bands = np.unique(obj["band"][vis])
    for b in np.unique(bq):
        sel = bq == b
        if b in vis_bands:
            src = b
        else:
            lw = np.log(pivot[vis_bands])
            src = vis_bands[np.argmin(np.abs(lw - np.log(pivot[b])))]
        m = vis & (obj["band"] == src)
        order = np.argsort(obj["t"][m])
        t, f, e = obj["t"][m][order], obj["f"][m][order], obj["e"][m][order]
        x = tq[sel]
        j = np.clip(np.searchsorted(t, x), 1, max(len(t) - 1, 1))
        if len(t) == 1:
            mu[sel], var[sel] = f[0], e[0] ** 2
            continue
        t0, t1 = t[j - 1], t[j]
        w = np.clip((x - t0) / np.where(t1 > t0, t1 - t0, 1.0), 0.0, 1.0)
        mu[sel] = (1 - w) * f[j - 1] + w * f[j]
        var[sel] = ((1 - w) * e[j - 1]) ** 2 + (w * e[j]) ** 2
    return mu, var


def _matern32(x1: np.ndarray, x2: np.ndarray, amp: float, lt: float) -> np.ndarray:
    dt = (x1[:, None, 0] - x2[None, :, 0]) / lt
    dl = (x1[:, None, 1] - x2[None, :, 1]) / LAMBDA_SCALE
    r = np.sqrt(3.0 * (dt * dt + dl * dl))
    return amp * amp * (1.0 + r) * np.exp(-r)


def _gp_nll(params: np.ndarray, x: np.ndarray, y: np.ndarray, e2: np.ndarray, lt: float | None):
    amp = math.exp(params[0])
    ltv = math.exp(params[1]) if lt is None else lt
    k = _matern32(x, x, amp, ltv)
    k[np.diag_indices_from(k)] += e2 + 1e-8
    try:
        c = np.linalg.cholesky(k)
    except np.linalg.LinAlgError:
        return 1e25
    a = np.linalg.solve(c, y)
    return 0.5 * float(a @ a) + float(np.log(np.diag(c)).sum())


def fit_gp(obj: dict, vis: np.ndarray, pivot: np.ndarray, lt: float | None = None) -> dict:
    """Fit the GP to an object's visible points.

    Parameters
    ----------
    obj : dict
    vis : numpy.ndarray
        Boolean, the visible points.
    pivot : numpy.ndarray
        Pivot wavelength of each band index.
    lt : float, optional
        Fixed time length scale (days); None fits it.

    Returns
    -------
    dict
        ``amp``, ``lt``, ``scale`` and the arrays needed to predict.
    """
    from scipy.optimize import minimize

    x = np.column_stack([obj["t"][vis], pivot[obj["band"][vis]]])
    f, e = obj["f"][vis], obj["e"][vis]
    det = obj["det"][vis]
    scale = float(np.max(np.abs(f[det]))) if det.any() else float(np.max(np.abs(f)) or 1.0)
    scale = max(scale, 1e-6)
    y, e2 = f / scale, (e / scale) ** 2
    if lt is None:
        p0, bounds = [0.0, math.log(20.0)], [(math.log(0.01), math.log(10.0)),
                                             (math.log(1.0), math.log(300.0))]  # fmt: skip
    else:
        p0, bounds = [0.0, 0.0], [(math.log(0.01), math.log(10.0)), (0.0, 0.0)]
    res = minimize(_gp_nll, p0, args=(x, y, e2, lt), method="L-BFGS-B", bounds=bounds)
    amp = math.exp(res.x[0])
    ltv = math.exp(res.x[1]) if lt is None else lt
    return {"amp": amp, "lt": ltv, "scale": scale, "x": x, "y": y, "e2": e2}


def predict_gp(fit: dict, xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GP mean and variance (flux units) at new points.

    Parameters
    ----------
    fit : dict
        From :func:`fit_gp`.
    xq : numpy.ndarray
        [[time, wavelength], ...].

    Returns
    -------
    (mean, variance)
    """
    k = _matern32(fit["x"], fit["x"], fit["amp"], fit["lt"])
    k[np.diag_indices_from(k)] += fit["e2"] + 1e-8
    c = np.linalg.cholesky(k)
    ks = _matern32(fit["x"], xq, fit["amp"], fit["lt"])
    alpha = np.linalg.solve(c.T, np.linalg.solve(c, fit["y"]))
    v = np.linalg.solve(c, ks)
    mu = ks.T @ alpha
    var = np.clip(fit["amp"] ** 2 - (v * v).sum(0), 1e-12, None)
    return mu * fit["scale"], var * fit["scale"] ** 2


def _gp_one(args: tuple) -> tuple[np.ndarray, np.ndarray] | float:
    obj, hid, pivot, lt, mode = args
    if mode == "fit_lt":  # full light curve, fitted time scale only
        return fit_gp(obj, np.ones(len(obj["t"]), bool), pivot)["lt"]
    fit = fit_gp(obj, ~hid, pivot, lt)
    xq = np.column_stack([obj["t"][hid], pivot[obj["band"][hid]]])
    return predict_gp(fit, xq)


def _pool_init() -> None:
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

        threadpool_limits(1)
    except ImportError:  # pragma: no cover
        pass


def run_gp(objs, hids, pivot, lt, jobs):
    """GP predictions for every object with hidden points (parallel)."""
    todo = [i for i, h in enumerate(hids) if h is not None]
    out: list[Any] = [None] * len(objs)
    with ProcessPoolExecutor(jobs, initializer=_pool_init) as ex:
        args = [(objs[i], hids[i], pivot, lt, "predict") for i in todo]
        for i, r in zip(todo, ex.map(_gp_one, args, chunksize=16), strict=True):
            out[i] = r
    return out


def shared_time_scale(objs, pivot, jobs, n: int = 3000, seed: int = 0) -> float:
    """Median fitted time length scale over up to ``n`` training objects."""
    rng = np.random.default_rng(seed)
    pick = [objs[i] for i in rng.permutation(len(objs))[:n] if objs[i]["det"].sum() >= 3]
    with ProcessPoolExecutor(jobs, initializer=_pool_init) as ex:
        lts = list(ex.map(_gp_one, [(o, None, pivot, None, "fit_lt") for o in pick],
                          chunksize=16))  # fmt: skip
    return float(np.median([float(x) for x in lts]))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- neural process


def build_np(n_band: int = 2, width: int = 128) -> Any:
    """The attentive conditional neural process.

    Parameters
    ----------
    n_band : int, default 2
        Band features per point.
    width : int, default 128

    Returns
    -------
    torch.nn.Module
        Called as ``net(ctx, cmask, qry)`` with ctx [B, L, 4 + n_band] (time, flux, error, S/N and
    band features of visible points), cmask [B, L] and qry [B, Q, 1 + n_band] (time and band of
    hidden points); returns mean and log standard deviation [B, Q] in units of the object's scale.
    """
    import torch
    from torch import nn

    def mlp(n_in: int, n_out: int) -> nn.Module:
        return nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width),
                             nn.ReLU(), nn.Linear(width, n_out))  # fmt: skip

    class NP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = mlp(4 + n_band, width)
            self.key = mlp(1 + n_band, width)
            self.att = nn.MultiheadAttention(width, 4, batch_first=True)
            self.dec = mlp(2 * width + 1 + n_band, 2)

        def forward(self, ctx, cmask, qry):
            v = self.enc(ctx)
            k = self.key(ctx[..., [0] + list(range(4, ctx.shape[-1]))])
            q = self.key(qry)
            a, _ = self.att(q, k, v, key_padding_mask=~cmask, need_weights=False)
            m = cmask[..., None].float()
            mean = (v * m).sum(1) / m.sum(1).clamp(min=1)
            h = self.dec(torch.cat([a, mean[:, None].expand(-1, q.shape[1], -1), qry], dim=-1))
            return h[..., 0], h[..., 1].clamp(-7, 3)

    return NP()


def _np_batch(objs, hids, idx, bandf, device):
    """Pad visible and hidden points of objects ``idx`` into tensors."""
    import torch

    rows = [(objs[i], hids[i]) for i in idx]
    lc = max(int((~h).sum()) for _, h in rows)
    lq = max(int(h.sum()) for _, h in rows)
    nb = bandf.shape[1]
    nrow = len(rows)
    ctx = np.zeros((nrow, lc, 4 + nb), np.float32)
    cm = np.zeros((nrow, lc), bool)
    qry = np.zeros((nrow, lq, 1 + nb), np.float32)
    y = np.zeros((nrow, lq), np.float32)
    ye = np.ones((nrow, lq), np.float32)
    qm = np.zeros((nrow, lq), bool)
    scale = np.ones(nrow, np.float32)
    for r, (o, h) in enumerate(rows):
        v = ~h
        dv = v & o["det"]
        s = float(np.max(np.abs(o["f"][dv]))) if dv.any() else float(np.max(np.abs(o["f"][v])))
        s = max(s, 1e-3)
        scale[r] = s
        nv, nh = int(v.sum()), int(h.sum())
        ctx[r, :nv, 0] = o["t"][v] / 100.0
        ctx[r, :nv, 1] = o["f"][v] / s
        ctx[r, :nv, 2] = o["e"][v] / s
        ctx[r, :nv, 3] = np.arcsinh(o["f"][v] / np.maximum(o["e"][v], 1e-3)) / 3.0
        ctx[r, :nv, 4:] = bandf[o["band"][v]]
        cm[r, :nv] = True
        qry[r, :nh, 0] = o["t"][h] / 100.0
        qry[r, :nh, 1:] = bandf[o["band"][h]]
        y[r, :nh] = o["f"][h] / s
        ye[r, :nh] = o["e"][h] / s
        qm[r, :nh] = True
    t = {k: torch.as_tensor(v, device=device) for k, v in
         dict(ctx=ctx, cm=cm, qry=qry, y=y, ye=ye, qm=qm, scale=scale).items()}  # fmt: skip
    return t


def _np_loss(net, b):
    import torch

    mu, logs = net(b["ctx"], b["cm"], b["qry"])
    var = torch.exp(2 * logs) + b["ye"] ** 2
    nll = 0.5 * (torch.log(2 * math.pi * var) + (b["y"] - mu) ** 2 / var)
    w = b["qm"].float()
    return (nll * w).sum() / w.sum().clamp(min=1)


def train_np(
    train_objs: list[dict],
    val_objs: list[dict],
    bandf: np.ndarray,
    seed: int,
    sc: dict,
    device: Any,
) -> Any:
    """Train the neural process with random hiding (both tasks); early stopping on val.

    Parameters
    ----------
    train_objs, val_objs : list of dict
    bandf : numpy.ndarray
        Band features per band index.
    seed : int
    sc : dict
        ``interpolate`` settings (epochs, patience, batch size, learning rate).
    device : torch.device

    Returns
    -------
    torch.nn.Module
    """
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_np(bandf.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc.get("lr", 1e-3)), weight_decay=1e-4)
    bs = int(sc.get("batch_size", 128))
    val_h = [hidden_sets(val_objs, t, seed + NP_SEED_OFFSET) for t in TASKS]
    val_sets = []
    for hs in val_h:
        idx = [i for i, h in enumerate(hs) if h is not None and h.any() and (~h).any()]
        val_sets.append((hs, idx))
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(int(sc.get("epochs", 60))):
        net.train()
        hids = [hide(o, TASKS[int(rng.integers(2))], rng) for o in train_objs]
        idx = [i for i, h in enumerate(hids) if h is not None and h.any() and (~h).any()]
        rng.shuffle(idx)
        for k in range(0, len(idx), bs):
            b = _np_batch(train_objs, hids, idx[k : k + bs], bandf, device)
            loss = _np_loss(net, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for hs, vidx in val_sets:
                for k in range(0, len(vidx), 512):
                    b = _np_batch(val_objs, hs, vidx[k : k + 512], bandf, device)
                    m = int(b["qm"].sum())
                    tot += float(_np_loss(net, b)) * m
                    n += m
        v = tot / max(n, 1)
        logger.info("T6 np seed %d epoch %d val nll %.4f", seed, epoch, v)
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(sc.get("patience", 6)):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net


def predict_np(net, objs, hids, bandf, device):
    """Neural-process mean and variance (flux units) at the hidden points of each object."""
    import torch

    idx = [i for i, h in enumerate(hids) if h is not None]
    out: list[Any] = [None] * len(objs)
    net.eval()
    with torch.no_grad():
        for k in range(0, len(idx), 512):
            sub = idx[k : k + 512]
            b = _np_batch(objs, hids, sub, bandf, device)
            mu, logs = net(b["ctx"], b["cm"], b["qry"])
            s = b["scale"][:, None]
            mu, var = (mu * s).cpu().numpy(), (torch.exp(2 * logs) * s * s).cpu().numpy()
            for r, i in enumerate(sub):
                nh = int(hids[i].sum())
                out[i] = (mu[r, :nh].astype(float), var[r, :nh].astype(float))
    return out


# --------------------------------------------------------------------------------- scoring


def score(
    objs, hids, preds, groups: dict[int, str] | None = None, points: str = "detected"
) -> pd.DataFrame:
    """Scores of predictions at the hidden points (one row overall, one per group).

    Parameters
    ----------
    objs : list of dict
    hids : list
        Boolean array of hidden (or target) points per object, or None.
    preds : list
        (mean, variance) at those points per object, or None.
    groups : dict, optional
        Export class index -> class group.
    points : {"detected", "all"}
        Score only the detected points, or every point (non-detections included).

    Returns
    -------
    DataFrame
        Columns: group, n_objects, n_points, z_std, z_nmad, cover68, nll, abs_err and, when the
        objects have the noiseless flux, truth_z_std, truth_cover68, truth_abs_err.
    """
    cols: dict[str, list] = {"z": [], "nll": [], "ae": [], "g": [], "tz": [], "tae": []}
    has_true = bool(objs) and "true" in objs[0]
    n_obj: dict[str, int] = {}
    for o, h, p in zip(objs, hids, preds, strict=True):
        if h is None or p is None:
            continue
        mu, var = p
        d = o["det"][h] if points == "detected" else np.ones(int(h.sum()), bool)
        if not d.any():
            continue
        f, e = o["f"][h][d], o["e"][h][d]
        mu, var = mu[d], var[d]
        tot = var + e * e
        z = (mu - f) / np.sqrt(tot)
        nll = 0.5 * (np.log(2 * math.pi * tot / (e * e)) + z * z)
        g = groups.get(o["label"], "other") if groups else "all"
        n_obj[g] = n_obj.get(g, 0) + 1
        cols["z"].append(z)
        cols["nll"].append(nll)
        cols["ae"].append(np.abs(mu - f) / e)
        cols["g"].append(np.full(len(z), g, dtype=object))
        if has_true:
            tv = o["true"][h][d]
            cols["tz"].append((mu - tv) / np.sqrt(np.clip(var, 1e-12, None)))
            cols["tae"].append(np.abs(mu - tv) / e)
    if not cols["z"]:
        return pd.DataFrame()
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items() if v})

    def summarise(t: pd.DataFrame, n: int) -> dict:
        z = t["z"].to_numpy()
        r = {
            "n_objects": n,
            "n_points": len(t),
            "z_std": float(np.std(z)),
            "z_nmad": float(1.4826 * np.median(np.abs(z - np.median(z)))),
            "cover68": float(np.mean(np.abs(z) < 1)),
            "nll": float(t["nll"].mean()),
            "abs_err": float(t["ae"].median()),
        }
        if "tz" in t:
            tz = t["tz"].to_numpy()
            r.update(truth_z_std=float(np.std(tz)), truth_cover68=float(np.mean(np.abs(tz) < 1)),
                     truth_abs_err=float(t["tae"].median()))  # fmt: skip
        return r

    rows = [{"group": "all", **summarise(df, sum(n_obj.values()))}]
    if groups:
        sh = df[df["g"] != "other"]
        if len(sh):
            n_sh = sum(v for k, v in n_obj.items() if k != "other")
            rows.append({"group": "shared", **summarise(sh, n_sh)})
        for gname, t in df.groupby("g"):
            rows.append({"group": str(gname), **summarise(t, n_obj[str(gname)])})
    return pd.DataFrame(rows)


def _groups(export_dir: Path, side: str, cmap: BenchClassMap) -> dict[int, str]:
    man = json.loads((Path(export_dir) / "manifest.json").read_text())
    gof = cmap.group_of(side)
    return {i: gof.get(m, "other") for i, m in enumerate(man["class_map"]["labels"])}


# ------------------------------------------------------------------------------------- run


def run_interpolate(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T6 and write its report to ``<run_dir>/T6``.

    Parameters
    ----------
    cfg : dict
        Run settings (``interpolate`` section).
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
    sc = cfg.get("interpolate") or {}
    jobs = int(sc.get("jobs", 16))
    models = list(sc.get("models", ["linear", "gp", "gp_shared", "np"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and sc.get("gpu_memory_gb"):
        frac = (
            float(sc["gpu_memory_gb"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.cuda.set_per_process_memory_fraction(min(frac, 1.0))
    ex = make_exports(cfg, paths, folder_name="exports_t6",
                      points=["time", "flux", "flux_err", "band", "detected"],
                      truth_sides=("elynx",))  # fmt: skip
    mask_seed = int(sc.get("mask_seed", 0))
    per_class = sc.get("test_per_class", 300)
    test = {s: load_objects(ex[s], "test", per_class, mask_seed) for s in SIDES}
    groups = {s: _groups(ex[s], s, cmap) for s in SIDES}
    pivot = {s: band_wavelengths(ex[s]) for s in SIDES}
    hids = {(s, t): hidden_sets(test[s], t, mask_seed) for s in SIDES for t in TASKS}
    rows: list[dict] = []
    by_group: list[pd.DataFrame] = []

    def add(model, run, task, seed, objs, h, p, g):
        for pts in POINTS:
            df = score(objs, h, p, g, pts)
            if df.empty:
                continue
            meta = {"model": model, "run": run, "task": task, "seed": seed, "scored": pts}
            for which in ("all", "shared"):
                hit = df[df["group"] == which]
                if len(hit):
                    rows.append({**meta, "objects": which, **hit.iloc[0].drop("group").to_dict()})
            by_group.append(df.assign(**meta))

    def runs_for(train_side):
        return [("elynx", "elynx"), ("transfer", "elasticc")] if train_side == "elynx" else [
            ("upper", "elasticc")]  # fmt: skip

    if "linear" in models or "gp" in models:
        for s in SIDES:
            for t in TASKS:
                h = hids[(s, t)]
                preds = {}
                if "linear" in models:
                    preds["linear"] = [None if hh is None else
                                       predict_linear(o, hh, pivot[s][0])
                                       for o, hh in zip(test[s], h, strict=True)]  # fmt: skip
                if "gp" in models:
                    logger.info("T6 gp: %s %s (%d objects)", s, t, len(test[s]))
                    preds["gp"] = run_gp(test[s], h, pivot[s][0], None, jobs)
                for m, p in preds.items():
                    runs = ["elynx"] if s == "elynx" else ["transfer", "upper"]
                    for rn in runs:
                        add(m, rn, t, 0, test[s], h, p, groups[s])
    train_cache: dict[str, list[dict]] = {}

    def train_objs(side):
        if side not in train_cache:
            train_cache[side] = load_objects(ex[side], "train", sc.get("train_per_class"), 0)
        return train_cache[side]

    if "gp_shared" in models:
        for side in SIDES:
            lt = shared_time_scale(train_objs(side), pivot[side][0], jobs)
            logger.info("T6 gp_shared: %s time scale %.1f d", side, lt)
            rows.append({"model": "gp_shared", "run": f"time_scale_{side}", "task": "-",
                         "seed": 0, "objects": "-", "lt_days": lt})  # fmt: skip
            for rn, ts in runs_for(side):
                for t in TASKS:
                    p = run_gp(test[ts], hids[(ts, t)], pivot[ts][0], lt, jobs)
                    add("gp_shared", rn, t, 0, test[ts], hids[(ts, t)], p, groups[ts])
    if "np" in models:
        steps = Steps("T6", len(SIDES) * len(sc.get("seeds", [0, 1, 2])))
        for side in SIDES:
            val = load_objects(ex[side], "val", sc.get("val_per_class"), 0)
            bf = _np_bands(pivot[side])
            for seed in [int(x) for x in sc.get("seeds", [0, 1, 2])]:
                steps(f"np {side} seed {seed}")
                net = train_np(train_objs(side), val, bf, seed, sc, dev)
                for rn, ts in runs_for(side):
                    bt = _np_bands(pivot[ts])
                    for t in TASKS:
                        p = predict_np(net, test[ts], hids[(ts, t)], bt, dev)
                        add("np", rn, t, seed, test[ts], hids[(ts, t)], p, groups[ts])
            del val
    return write_report(cfg, rows, pd.concat(by_group, ignore_index=True) if by_group else None)


def _np_bands(pv: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    pivot, width = pv
    return np.column_stack([(np.log10(pivot) - 3.8) / 0.3, width * 5.0]).astype(np.float32)


def write_report(cfg: dict, rows: list[dict], by_group: pd.DataFrame | None) -> Path:
    """Write T6's report.

    Parameters
    ----------
    cfg : dict
    rows : list of dict
        One row per (model, run, task, seed) with its overall scores.
    by_group : DataFrame, optional
        The same scores per class group.

    Returns
    -------
    Path
    """
    res = pd.DataFrame(rows)
    scales = res[res["run"].str.startswith("time_scale")]
    res = res[~res["run"].str.startswith("time_scale")].drop(columns=["lt_days"], errors="ignore")
    if "scored" not in res:
        res["scored"] = "detected"
    keys = ["scored", "objects", "task", "model", "run"]
    summ = res.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summ.columns = ["_".join(map(str, c)) for c in summ.columns]
    summ = summ.reset_index()
    det = summ[summ["scored"] == "detected"]
    main = det[det["objects"] == "shared"] if (det["objects"] == "shared").any() else det
    nll = main.pivot_table(index=["task", "model"], columns="run", values="nll_mean")
    cov = main.pivot_table(index=["task", "model"], columns="run", values="cover68_mean")
    nll_all = det[det["objects"] == "all"].pivot_table(
        index=["task", "model"], columns="run", values="nll_mean"
    )
    alp = summ[summ["scored"] == "all"]
    alp = alp[alp["objects"] == "shared"] if (alp["objects"] == "shared").any() else alp
    rep = Report(Path(cfg["run_dir"]) / "T6", "T6: interpolation", cfg)
    rep.section(
        "How to read this",
        "Hidden points are predicted from the rest of each light curve. `points`: 20% of the "
        "detected points hidden; `band`: one whole band hidden. Runs: `elynx` (trained and "
        "tested on elynx), `transfer` (trained on elynx, tested on ELAsTiCC), `upper` (trained "
        "and tested on ELAsTiCC). `linear` and `gp` have no training, so their `transfer` and "
        "`upper` are the same. Lower `nll` is better (negative log-likelihood per point, in "
        "units of the point's error); `cover68` should be 0.68 and `z_std` 1 if the predicted "
        "errors are right. Means over seeds (the neural process); other models are run once. "
        "The main tables use only objects of class groups both sides have (`shared`); "
        "ELAsTiCC's classes that elynx does not simulate (variable stars, AGN, microlensing) "
        "are in the `all objects` table and `by_group.csv` (group `other`). The main tables "
        "score the hidden detected points; the `all points` tables also score hidden "
        "non-detections (column `scored` in the full table).",
    )
    rep.section("Negative log-likelihood, detected points (lower is better)")
    rep.table(nll.reset_index().set_index("task"))
    rep.section("Share inside the 68% interval, detected points (0.68 is right)")
    rep.table(cov.reset_index().set_index("task"))
    if not alp.empty:
        for metric, title in (("nll", "Negative log-likelihood"),
                              ("cover68", "Share inside the 68% interval")):  # fmt: skip
            tab = alp.pivot_table(index=["task", "model"], columns="run", values=f"{metric}_mean")
            rep.section(f"{title}, all points (non-detections included)")
            rep.table(tab.reset_index().set_index("task"))
    rep.section(
        "Negative log-likelihood, detected points, all objects (incl. classes elynx lacks)"
    )
    rep.table(nll_all.reset_index().set_index("task"))
    if not scales.empty:
        rep.section("Shared GP time scale", "Median fitted time length scale per training side.")
        rep.table(scales.set_index("run")[["lt_days"]])
    rep.section("All runs")
    rep.table(summ.set_index("scored"))
    rep.add_numbers("runs", rows)
    if by_group is not None:
        folder = Path(cfg["run_dir"]) / "T6"
        folder.mkdir(parents=True, exist_ok=True)
        by_group.to_csv(folder / "by_group.csv", index=False)
    path = rep.write()
    logger.info("T6 report: %s", path)
    return path
