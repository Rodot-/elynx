"""T13 (issue #138): how much one 4MOST classification spectrum helps.

ELAsTiCC has no spectra, so this test is inside elynx (like T8, T10 and T12):

- **Objects:** the T3 subsample of the training dataset that has a 4MOST spectrum, either the
  TiDES-like one stored in the dataset (``spectra: {}``: a random 4MOST visit while the object
  waits in the queue) or, optionally, one from a second copy of the dataset where every object
  TiDES picks is observed (``elynx add-spectra --visits all``; ``spectra.more``). They are split
  per class into train 70%, val 10% and test 20%.
- **Three versions, scored on the same test objects with their TiDES-like spectrum:** ``lc`` (T4's
  network on the LSST light curve), ``spec`` (a small 1D convolutional network on the spectrum)
  and ``lc+spec`` (both, joined before the classifier).
- **Two training sets:** ``tides``, the training objects with a TiDES-like spectrum; ``more``,
  every training object with a spectrum from either set. Validation and test always use the
  TiDES-like spectra, so the second set shows what extra training spectra are worth.
- **By S/N:** balanced accuracy in bins of the test spectrum's ``SPEC_SNR15`` (TiDES counts 5 or
  more as classifiable).
- **Redshift:** for the same test objects, the host photo-z error against the redshift from a
  classifiable spectrum (``SPEC_Z``).

Spectra are summed into bins three times wider (45 A), then given to the network as two rows: the
flux divided by its own typical size, and the S/N per bin (``asinh(flux / error) / 3``); the
brightness (log of that typical size) is one more input.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import scores
from .progress import Steps
from .report import Report
from .sequence import _Encoder, _label_table, _names, build_network
from .stored import confusion_rows

logger = logging.getLogger(__name__)

VARIANTS = ("lc", "spec", "lc+spec")
SNR_BINS = (0.0, 3.0, 5.0, 10.0, np.inf)
REBIN = 3


# --------------------------------------------------------------------------- spectra
def read_spectra(dataset: str | Path) -> pd.DataFrame:
    """Every spectrum of a dataset: DATASET, MODEL, SNID, FLUX and FLUXERR (arrays).

    Parameters
    ----------
    dataset : str or Path
        Dataset folder, or its name in ``$ELYNX_OUTPUT_DIR``.

    Returns
    -------
    pandas.DataFrame
        One row per spectrum (empty if the dataset has none).
    """
    import json

    from ..catalog import find_dataset

    ddir = find_dataset(dataset)
    meta = ddir / "A_DATASET.json"
    name = (
        json.loads(meta.read_text()).get("genversion", ddir.name) if meta.exists() else ddir.name
    )
    frames = []
    for f in sorted(ddir.glob(f"{name}_*/parquet/*_SPEC.parquet")):
        d = pd.read_parquet(f, columns=["SNID", "FLUX", "FLUXERR"])
        d["MODEL"] = f.parent.parent.name[len(name) + 1 :]
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=["DATASET", "MODEL", "SNID", "FLUX", "FLUXERR"])
    out = pd.concat(frames, ignore_index=True)
    out["DATASET"] = name
    out["SNID"] = out["SNID"].astype(str)
    return out


def spectrum_inputs(flux: np.ndarray, err: np.ndarray, rebin: int = REBIN) -> np.ndarray:
    """Network inputs from spectra: (N, 3, L) with flux / size, S/N, and log size.

    Parameters
    ----------
    flux, err : ndarray
        (N, bins) flux and its error.
    rebin : int, default 3
        Bins summed together.

    Returns
    -------
    ndarray
        float32 (N, 3, bins // rebin). Row 0: the flux over its typical size (1.48 x median
        absolute flux), clipped to +-10; row 1: ``asinh(flux / error) / 3``; row 2: the
        standardized log10 of the typical size, the same in every bin.
    """
    n, m = flux.shape
    nb = m // rebin
    f = flux[:, : nb * rebin].reshape(n, nb, rebin).sum(-1)
    e = np.sqrt((err[:, : nb * rebin] ** 2).reshape(n, nb, rebin).sum(-1))
    f, e = np.nan_to_num(f), np.nan_to_num(e, nan=np.inf)
    size = 1.4826 * np.median(np.abs(f), axis=1) + 1e-30
    x0 = np.clip(f / size[:, None], -10, 10)
    x1 = np.arcsinh(f / np.where(e > 0, e, np.inf)) / 3.0
    x2 = np.broadcast_to(((np.log10(size) + 16.0) / 1.5)[:, None], f.shape)
    return np.stack([x0, x1, x2], axis=1).astype(np.float32)


def _spec_table(spectra: pd.DataFrame) -> dict[tuple[str, str], int]:
    return {
        (d, s): i for i, (d, s) in enumerate(zip(spectra["DATASET"], spectra["SNID"], strict=True))
    }


# --------------------------------------------------------------------------- export
def make_export(cfg: dict, paths: dict[str, str], force: bool = False) -> Path:
    """Export the T3 subsample's objects that have a spectrum, split per class 70/10/20.

    Parameters
    ----------
    cfg : dict
        Run settings (``spectra`` section).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    force : bool
        Remake an existing export.

    Returns
    -------
    Path
        The export folder.
    """
    from ..catalog import Catalog
    from ..classmap import ClassMap
    from ..export import export
    from ..prepare import Prepare
    from ..splits import Split

    sc = cfg.get("spectra") or {}
    folder = Path(cfg["run_dir"]) / "exports_t13" / "elynx"
    if (folder / "manifest.json").exists() and not force:
        return folder
    sub = pd.read_parquet(paths["elynx"], columns=["DATASET", "MODEL", "SNID"])
    sub["SNID"] = sub["SNID"].astype(str)
    have = read_spectra(cfg["train"])[["DATASET", "SNID"]]
    if sc.get("more"):
        more = read_spectra(sc["more"])[["DATASET", "SNID"]]
        have = pd.concat([have, more]).drop_duplicates()
    sub = sub.merge(have, on=["DATASET", "SNID"])
    cat = Catalog.open(cfg["train"], columns=["SPEC_SNR15"])
    keys = cat.table[["DATASET", "MODEL", "SNID"]].astype({"SNID": str})
    keep = keys.merge(sub.assign(_k=1), how="left", on=["DATASET", "MODEL", "SNID"])["_k"]
    cat = cat._subset(keep.notna().to_numpy())
    split = Split.make(cat, method="random", fractions=(0.7, 0.1, 0.2),
                       seed=int(sc.get("split_seed", 0)))  # fmt: skip
    models = sorted(cat.table["MODEL"].unique())
    prep = Prepare(
        points=["time", "flux", "flux_err", "band"],
        surveys=["LSST"],
        window=None,
        anchor="first_detection",
        max_points=int(sc.get("max_points", 400)),
        shorten="even",
        targets=["class"],
        classes=ClassMap("models_elynx", {m: [m] for m in models}),
        band_features=["curve_summary"],
    )
    export(cat, split, prep, folder, overwrite=True, log=logger.info)
    return folder


# --------------------------------------------------------------------------- network
def build_spectrum_network(kind: str, n_in: int, n_bins: int, use_lc: bool, n_out: int) -> Any:
    """A 1D convolutional network on the spectrum, alone or joined with T4's network.

    Parameters
    ----------
    kind : {"gru", "transformer"}
        T4's network, with ``use_lc``.
    n_in : int
        Inputs per light-curve point.
    n_bins : int
        Spectrum bins (0: no spectrum).
    use_lc : bool
        Use the light curve.
    n_out : int
        Classes.

    Returns
    -------
    torch.nn.Module
        Called as ``net(x, mask, spec)``; ``spec`` is (B, 3, n_bins) or None.
    """
    from torch import nn

    w = 32 if n_bins else 0

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = None
            if n_bins:
                self.enc = nn.Sequential(
                    nn.Conv1d(3, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                    nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                    nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(),
                    nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(64, w),
                )  # fmt: skip
            self.base = build_network(kind, n_in, w, n_out) if use_lc else None
            self.head = None
            if not use_lc:
                self.head = nn.Sequential(
                    nn.ReLU(), nn.Dropout(0.1), nn.Linear(w, 64), nn.ReLU(), nn.Linear(64, n_out)
                )

        def forward(self, x, mask, spec=None):
            e = self.enc(spec) if self.enc is not None else None
            if self.base is not None:
                return self.base(x, mask, e)
            assert self.head is not None and e is not None
            return self.head(e)

    return Net()


# --------------------------------------------------------------------------- training
def _part_spectra(loader: Any, table: dict, x: np.ndarray, device: Any) -> tuple[Any, Any]:
    """Spectrum inputs and a has-spectrum mask for every object of a loader's part, by index."""
    import torch

    n = len(loader.dataset)
    keys = loader.dataset.keys(np.arange(n))
    rows = np.array([table.get((str(d), str(s)), -1) for d, s in keys])
    out = np.zeros((n, *x.shape[1:]), np.float32)
    ok = rows >= 0
    out[ok] = x[rows[ok]]
    return torch.as_tensor(out, device=device), torch.as_tensor(ok, device=device)


def train_and_predict(
    export_dir: Path,
    level: str,
    variant: str,
    train_set: str,
    seed: int,
    cmap: BenchClassMap,
    sc: dict,
    spectra: dict[str, tuple[dict, np.ndarray]],
    device: Any,
) -> dict[str, np.ndarray]:
    """Train one network and predict the test objects that have a TiDES-like spectrum.

    Parameters
    ----------
    export_dir : Path
    level : {"fine", "broad"}
    variant : {"lc", "spec", "lc+spec"}
    train_set : {"tides", "more"}
        Train on objects with a TiDES-like spectrum, or with any spectrum.
    seed : int
    cmap : BenchClassMap
    sc : dict
        ``spectra`` settings (network, epochs, patience, batch size, learning rate).
    spectra : dict
        "tides" (and "more") -> (key table, network inputs) from :func:`spectrum_inputs`.
    device : torch.device

    Returns
    -------
    dict
        "true", "pred" (class names) and "index" (test positions) of the scored objects.
    """
    import torch

    from ..torch_data import make_loader

    torch.manual_seed(seed)
    names = _names(cmap, level)
    lab = torch.as_tensor(_label_table(export_dir, "elynx", level, cmap, names), device=device)
    enc = _Encoder(export_dir, device)
    mem = "cuda" if device.type == "cuda" else True
    use_lc, use_spec = variant != "spec", variant != "lc"
    bs, ebs = int(sc.get("batch_size", 256)), int(sc.get("eval_batch_size", 1024))
    loaders = {
        "train": make_loader(export_dir, "train", batch_size=bs, in_memory=mem, seed=seed),
        "val": make_loader(export_dir, "val", batch_size=ebs, in_memory=mem, seed=seed),
        "test": make_loader(export_dir, "test", batch_size=ebs, in_memory=mem, seed=seed),
    }
    tab_t, x_t = spectra["tides"]
    spec: dict[str, Any] = {}
    has: dict[str, Any] = {}
    for part, ld in loaders.items():
        spec[part], has[part] = _part_spectra(ld, tab_t, x_t, device)
    if train_set == "more":
        tab_m, x_m = spectra["more"]
        sm, hm = _part_spectra(loaders["train"], tab_m, x_m, device)
        use_more = hm & ~has["train"]  # a TiDES-like spectrum first, if there is one
        spec["train"] = torch.where(use_more[:, None, None], sm, spec["train"])
        has["train"] = has["train"] | hm

    counts = torch.zeros(len(names), device=device)
    for b in make_loader(export_dir, "train", batch_size=1024, in_memory=mem):
        idx = b["index"].long().to(device)
        y = lab[b["class"].long().to(device)]
        y = y[has["train"][idx] & (y >= 0)]
        counts += torch.bincount(y, minlength=len(names)).float()
    weight = (counts.sum() / counts.clamp(min=1) / len(names)).clamp(max=50)
    n_bins = int(x_t.shape[-1]) if use_spec else 0
    net = build_spectrum_network(str(sc.get("model", "gru")), 6, n_bins, use_lc,
                                 len(names)).to(device)  # fmt: skip
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc.get("lr", 1e-3)), weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)

    def run(part: str, train: bool):
        net.train(train)
        ys, ps, ix = [], [], []
        for b in loaders[part]:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            idx = b["index"].long()
            y = lab[b["class"].long()]
            keep = (y >= 0) & has[part][idx]
            if not keep.any():
                continue
            x, mask, _ = enc(b, False)
            s = spec[part][idx[keep]] if use_spec else None
            with torch.set_grad_enabled(train):
                out = net(x[keep], mask[keep], s)
                if train:
                    loss = lossf(out, y[keep])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            ys.append(y[keep].cpu().numpy())
            ps.append(out.argmax(-1).detach().cpu().numpy())
            ix.append(idx[keep].cpu().numpy())
        return np.concatenate(ys), np.concatenate(ps), np.concatenate(ix)

    best, best_state, bad, epoch = -1.0, None, 0, 0
    for epoch in range(int(sc.get("epochs", 100))):
        loaders["train"].set_epoch(epoch)
        run("train", True)
        yv, pv, _ = run("val", False)
        ba = scores(yv, pv)["balanced_accuracy"]
        if ba > best:
            best, bad = ba, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(sc.get("patience", 8)):
                break
    net.load_state_dict(best_state)
    y, p, ix = run("test", False)
    nm = np.array(names)
    logger.info("T13 %s %s %s seed %d: best val %.3f, %d epochs", level, variant, train_set,
                seed, best, epoch + 1)  # fmt: skip
    return {"true": nm[y], "pred": nm[p], "index": ix}


def _test_values(export_dir: Path, cfg: dict) -> pd.DataFrame:
    """SPEC_SNR15, SPEC_Z, host photo-z and true redshift of the test objects, by position."""
    from ..catalog import Catalog
    from ..torch_data import make_loader

    te = make_loader(export_dir, "test", batch_size=1024)
    keys = pd.DataFrame(te.dataset.keys(np.arange(len(te.dataset))), columns=["DATASET", "SNID"])
    keys["SNID"] = keys["SNID"].astype(str)
    cols = ["SPEC_SNR15", "SPEC_Z", "HOSTGAL_PHOTOZ", "SIM_REDSHIFT_CMB"]
    cat = Catalog.open(cfg["train"], columns=cols).table
    cat["SNID"] = cat["SNID"].astype(str)
    return keys.merge(cat[["DATASET", "SNID", *cols]], on=["DATASET", "SNID"], how="left")


def redshift_rows(values: pd.DataFrame, snr_classify: float = 5.0) -> list[dict]:
    """Host photo-z against spectrum redshift for the test objects with a TiDES-like spectrum.

    Parameters
    ----------
    values : pandas.DataFrame
        From the test objects: SPEC_SNR15, SPEC_Z, HOSTGAL_PHOTOZ, SIM_REDSHIFT_CMB.
    snr_classify : float
        S/N from which a spectrum gives a redshift.

    Returns
    -------
    list of dict
        One row per source (``photo-z``, ``spectrum``): objects, median |dz|/(1+z), and the share
        with |dz|/(1+z) > 0.15.
    """
    v = values[values["SPEC_SNR15"] > 0]
    z = v["SIM_REDSHIFT_CMB"].to_numpy(float)
    out = []
    for name, col, ok in (
        ("photo-z", "HOSTGAL_PHOTOZ", v["HOSTGAL_PHOTOZ"].to_numpy(float) > 0),
        ("spectrum", "SPEC_Z", v["SPEC_SNR15"].to_numpy(float) >= snr_classify),
    ):
        ok &= v[col].to_numpy(float) > 0
        dz = np.abs(v[col].to_numpy(float)[ok] - z[ok]) / (1 + z[ok])
        out.append({
            "source": name, "objects": int(ok.sum()),
            "share_of_test": float(ok.mean()) if len(ok) else 0.0,
            "median_dz": float(np.median(dz)) if len(dz) else np.nan,
            "outliers_0.15": float((dz > 0.15).mean()) if len(dz) else np.nan,
        })  # fmt: skip
    return out


def run_spectra(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T13 and write its report to ``<run_dir>/T13``.

    Parameters
    ----------
    cfg : dict
        Run settings (``spectra`` section).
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
    sc = dict(cfg.get("spectra") or {})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and sc.get("gpu_memory_gb"):
        frac = (
            float(sc["gpu_memory_gb"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.cuda.set_per_process_memory_fraction(min(frac, 1.0))
    ex = make_export(cfg, paths)
    spectra: dict[str, tuple[dict, np.ndarray]] = {}
    for key, ds in (("tides", cfg["train"]), ("more", sc.get("more"))):
        if not ds:
            continue
        sp = read_spectra(ds)
        flux = np.stack([np.asarray(v, float) for v in sp["FLUX"]])
        err = np.stack([np.asarray(v, float) for v in sp["FLUXERR"]])
        x = spectrum_inputs(flux, err)
        spectra[key] = (_spec_table(sp), x)
    sets = ["tides"] + (["more"] if "more" in spectra else [])
    seeds = [int(s) for s in sc.get("seeds", [0, 1, 2, 3, 4])]
    levels = list(sc.get("levels", ["fine", "broad"]))
    vals = _test_values(ex, cfg)
    snr = vals["SPEC_SNR15"].to_numpy(float)
    steps = Steps("T13", len(levels) * len(seeds) * len(VARIANTS) * len(sets))
    rows: list[dict] = []
    by_snr: list[dict] = []
    per_class: list[dict] = []
    confusion: list[dict] = []
    for level in levels:
        for seed in seeds:
            for tset in sets:
                for variant in VARIANTS:
                    steps(f"{level} {variant} {tset} seed {seed}")
                    r = train_and_predict(ex, level, variant, tset, seed, cmap, sc, spectra, dev)
                    lab = {"level": level, "variant": variant, "train_set": tset}
                    yt, yp = r["true"], r["pred"]
                    rows.append({**lab, "seed": seed, "n_test": len(yt), **scores(yt, yp)})
                    s = snr[r["index"]]
                    for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:], strict=True):
                        m = (s >= lo) & (s < hi)
                        if m.sum():
                            by_snr.append({**lab, "seed": seed, "snr": f"{lo:g}-{hi:g}",
                                           "n": int(m.sum()),
                                           **scores(yt[m], yp[m])})  # fmt: skip
                    for c in np.unique(yt):
                        m = yt == c
                        per_class.append({**lab, "seed": seed, "class": c, "n": int(m.sum()),
                                          "recall": float((yp[m] == c).mean())})  # fmt: skip
                    if seed == seeds[0]:
                        confusion += confusion_rows(yt, yp, lab)
    z_rows = redshift_rows(vals, float(sc.get("snr_classify", 5.0)))
    return write_report(cfg, rows, by_snr, per_class, z_rows, confusion)


def write_report(
    cfg: dict,
    rows: list[dict],
    by_snr: list[dict],
    per_class: list[dict],
    z_rows: list[dict],
    confusion: list[dict] | None = None,
) -> Path:
    """Write T13's report.

    Parameters
    ----------
    cfg : dict
        Run settings.
    rows, by_snr, per_class : list of dict
        Scores per run, per S/N bin and per class.
    z_rows : list of dict
        From :func:`redshift_rows`.
    confusion : list of dict, optional
        Confusion counts of the first seed.

    Returns
    -------
    Path
        The report file.
    """
    res = pd.DataFrame(rows)
    keys = ["level", "train_set", "variant"]
    summ = res.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summ.columns = ["_".join(map(str, c)) for c in summ.columns]
    summ = summ.reset_index()
    rep = Report(Path(cfg["run_dir"]) / "T13", "T13: 4MOST spectra", cfg)
    rep.section(
        "How to read this",
        "Inside elynx only (ELAsTiCC has no spectra). Objects of the T3 subsample with a 4MOST "
        "spectrum, split per class 70/10/20; every score is on the same test objects, with "
        "their TiDES-like spectrum. `lc`: the light curve only (T4's network); `spec`: the "
        "spectrum only; "
        "`lc+spec`: both. Training set `tides`: objects with a TiDES-like spectrum; `more`: also "
        "objects whose only spectrum comes from the copy where every object TiDES picks is "
        "observed. Means and spreads over seeds.",
    )
    piv = summ.pivot_table(index=["level", "train_set"], columns="variant",
                           values="balanced_accuracy_mean")  # fmt: skip
    rep.section("Balanced accuracy by version", "Mean over seeds.")
    rep.table(piv)
    if by_snr:
        s = pd.DataFrame(by_snr)
        s = s[s["train_set"] == "tides"]
        t = s.groupby(["level", "snr", "variant"])[["balanced_accuracy", "n"]].mean().reset_index()
        rep.section("By the spectrum's S/N (SPEC_SNR15)",
                    "Training set `tides`; mean over seeds. TiDES counts 5 or more as "
                    "classifiable.")  # fmt: skip
        rep.table(t.pivot_table(index=["level", "snr"], columns="variant",
                                values="balanced_accuracy"))  # fmt: skip
    if per_class:
        c = pd.DataFrame(per_class)
        c = c[(c["train_set"] == "tides")]
        rep.section("Recall per class", "Training set `tides`; mean over seeds.")
        rep.table(c.pivot_table(index=["level", "class"], columns="variant",
                                values="recall"))  # fmt: skip
    rep.section(
        "Redshift",
        "Test objects with a TiDES-like spectrum: the host photo-z against the redshift from a "
        "classifiable spectrum (|dz| / (1 + z)).",
    )
    rep.table(pd.DataFrame(z_rows).set_index("source"))
    rep.section("All runs")
    rep.table(summ.set_index("level"))
    rep.add_numbers("runs", rows)
    rep.add_numbers("by_snr", by_snr)
    rep.add_numbers("per_class", per_class)
    rep.add_numbers("redshift", z_rows)
    rep.add_numbers("confusion", confusion or [])
    path = rep.write()
    logger.info("T13 report: %s", path)
    return path
