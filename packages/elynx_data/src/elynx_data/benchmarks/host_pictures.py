"""T12 (issue #138): whether a picture of the host galaxy helps classify.

ELAsTiCC has no host pictures, so this test is inside elynx (like T8 and T10):

- **Objects:** the T3 subsample of the training dataset, exported with LSST points and the host
  catalogue values ELAsTiCC also has (photo-z, magnitudes, separation). The split (train 70%,
  val 10%, test 20%) groups objects **by host picture**: a look-alike HST picture can serve several
  hosts, and no picture is in two parts.
- **Three versions on the same test objects:** ``lc`` (T4's network on the light curve),
  ``lc+cat`` (+ the host catalogue values) and ``lc+cat+img`` (+ a small convolutional network on
  the host's simulated reference image, drawn for each batch by
  :class:`~elynx_data.host_images.HostImageLoader`; LSST g, r, i by default).
- **T12b, simulated -> real pictures:** ``lc+cat+img`` trained with simulated pictures of a survey
  whose real stamps exist (DECam, as the Legacy Surveys DR10 south), then tested on the same test
  objects twice: with simulated pictures and with the real Legacy Surveys stamps of their hosts.
  A drop means the simulated pictures differ from real ones in a way the network uses. Only
  objects with a good real stamp in every band are scored.

Images are scaled by their own noise (``asinh(image / 3 sigma)``, sigma from the stamp's edge), so
the network sees shapes and colours; the brightness is in the catalogue values.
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

VARIANTS = ("lc", "lc+cat", "lc+cat+img")
CATALOGUE = ["photoz", "host_mags", "host_position"]


def make_export(cfg: dict, paths: dict[str, str], force: bool = False) -> Path:
    """Export the elynx side of the T3 subsample, split by host picture.

    Parameters
    ----------
    cfg : dict
        Run settings (``host_pictures`` section).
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
    from ..prepare import OBJECT_GROUPS, Prepare
    from ..splits import Split

    hc = cfg.get("host_pictures") or {}
    folder = Path(cfg["run_dir"]) / "exports_t12" / "elynx"
    if (folder / "manifest.json").exists() and not force:
        return folder
    sub = pd.read_parquet(paths["elynx"], columns=["DATASET", "MODEL", "SNID"])
    sub["SNID"] = sub["SNID"].astype(str)
    cols = [c for g in CATALOGUE for c in OBJECT_GROUPS[g]] + ["HOSTGAL_OBJID"]
    cat = Catalog.open(cfg["train"], columns=cols)
    keys = cat.table[["DATASET", "MODEL", "SNID"]].astype({"SNID": str})
    keep = keys.merge(sub.assign(_k=1), how="left", on=["DATASET", "MODEL", "SNID"])["_k"]
    cat = cat._subset(keep.notna().to_numpy())
    split = Split.make(cat, method="host", fractions=(0.7, 0.1, 0.2),
                       seed=int(hc.get("split_seed", 0)), host_images=cfg["train"])  # fmt: skip
    models = sorted(cat.table["MODEL"].unique())
    prep = Prepare(
        points=["time", "flux", "flux_err", "band"],
        objects=list(CATALOGUE),
        surveys=["LSST"],
        window=None,
        anchor="first_detection",
        max_points=int(hc.get("max_points", 400)),
        shorten="even",
        targets=["class"],
        classes=ClassMap("models_elynx", {m: [m] for m in models}),
        band_features=["curve_summary"],
    )
    export(cat, split, prep, folder, overwrite=True, log=logger.info)
    return folder


def scale_images(img: Any, edge: int = 4) -> Any:
    """Scale images by their own noise: ``asinh(image / 3 sigma) / 3``.

    Parameters
    ----------
    img : torch.Tensor
        (B, bands, P, P) images.
    edge : int, default 4
        Width of the border (pixels) that sigma is measured on (median absolute deviation).

    Returns
    -------
    torch.Tensor
        Same shape; empty images stay 0.
    """
    import torch

    b = torch.cat(
        [img[..., :edge, :].flatten(-2), img[..., -edge:, :].flatten(-2),
         img[..., :, :edge].flatten(-2), img[..., :, -edge:].flatten(-2)], dim=-1,
    )  # fmt: skip
    med = b.median(-1, keepdim=True).values
    sig = 1.4826 * (b - med).abs().median(-1).values
    sig = torch.where(sig > 0, sig, torch.ones_like(sig))
    return torch.asinh(img / (3.0 * sig[..., None, None])) / 3.0


def build_picture_network(kind: str, n_in: int, n_obj: int, n_bands: int, n_out: int) -> Any:
    """T4's network, with an optional small convolutional network on the host picture.

    Parameters
    ----------
    kind : {"gru", "transformer"}
    n_in : int
        Inputs per point.
    n_obj : int
        Catalogue inputs per object (0 for none).
    n_bands : int
        Picture bands (0: no picture).
    n_out : int
        Classes.

    Returns
    -------
    torch.nn.Module
        Called as ``net(x, mask, obj, img)``; the picture's 32 numbers join the object inputs.
    """
    import torch
    from torch import nn

    w_img = 32 if n_bands else 0
    base = build_network(kind, n_in, n_obj + w_img, n_out)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = base
            self.cnn = None
            if n_bands:
                self.cnn = nn.Sequential(
                    nn.Conv2d(n_bands, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, w_img),
                )  # fmt: skip

        def forward(self, x, mask, obj=None, img=None):
            if self.cnn is not None:
                e = self.cnn(img)
                obj = e if obj is None else torch.cat([obj, e], dim=-1)
            return self.base(x, mask, obj)

    return Net()


def _images(batch: dict, survey: str, real: str | None) -> tuple[Any, Any]:
    """Scaled pictures of a batch and which objects may be scored (all, or a good real stamp)."""
    import torch

    if real is None:
        img = batch["host_image"][survey]
        return scale_images(img), torch.ones(len(img), dtype=torch.bool, device=img.device)
    img = batch["host_image_real"][real]
    bad = batch["host_bad_real"][real]
    good = (~bad).float().mean((-2, -1)).min(-1).values > 0.9
    good &= batch["has_host"].bool()
    return scale_images(torch.where(bad, torch.zeros_like(img), img)), good


def train_and_predict(
    export_dir: Path,
    level: str,
    variant: str,
    seed: int,
    cmap: BenchClassMap,
    hc: dict,
    device: Any,
    survey: str,
    bands: list[str],
    real: tuple[str, list[str]] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Train one network on the export's train split and predict its test split.

    Parameters
    ----------
    export_dir : Path
    level : {"fine", "broad"}
    variant : {"lc", "lc+cat", "lc+cat+img"}
    seed : int
    cmap : BenchClassMap
    hc : dict
        ``host_pictures`` settings (network, epochs, patience, batch size, learning rate, pixels).
    device : torch.device
    survey : str
        Survey card of the simulated pictures (e.g. "LSST").
    bands : list of str
        Its bands.
    real : tuple, optional
        (real source, its bands) in the same order as ``bands``: also predict the test split with
        the real stamps (T12b).

    Returns
    -------
    dict
        "test" (and "test_sim", "test_real" with ``real``) -> (true labels, predicted labels).
    """
    import torch

    from ..host_images import HostImageLoader
    from ..torch_data import make_loader

    torch.manual_seed(seed)
    names = _names(cmap, level)
    lab = torch.as_tensor(_label_table(export_dir, "elynx", level, cmap, names), device=device)
    enc = _Encoder(export_dir, device)
    mem = "cuda" if device.type == "cuda" else True
    use_cat, use_img = variant != "lc", variant.endswith("img")
    src = Path(hc["_train_dataset"])
    pix = int(hc.get("pixels", 32))

    def loader(part: str, train: bool, with_real: bool = False) -> Any:
        base = make_loader(export_dir, part, batch_size=int(hc.get("batch_size" if train else
                           "eval_batch_size", 256 if train else 1024)), in_memory=mem,
                           seed=seed)  # fmt: skip
        if not use_img:
            return base
        rl = [real[0]] if (with_real and real) else None
        rbands = {real[0]: real[1]} if rl and real else None
        return HostImageLoader(base, src, surveys=[survey], bands={survey: bands}, pixels=pix,
                               augment=train, seed=seed, real=rl, real_bands=rbands)  # fmt: skip

    tr, va = loader("train", True), loader("val", False)

    def inputs(b: dict, real_src: str | None = None):
        x, mask, obj = enc(b, use_cat)
        img, ok = (None, torch.ones(len(x), dtype=torch.bool, device=x.device))
        if use_img:
            img, ok = _images(b, survey, real_src)
        return x, mask, obj, img, ok

    counts = torch.zeros(len(names), device=device)
    for b in make_loader(export_dir, "train", batch_size=1024, in_memory=mem):
        y = lab[b["class"].long().to(device)]
        counts += torch.bincount(y[y >= 0], minlength=len(names)).float()
    weight = (counts.sum() / counts.clamp(min=1) / len(names)).clamp(max=50)
    n_obj = 0
    if use_cat:
        b0 = next(iter(make_loader(export_dir, "val", batch_size=2, in_memory=mem)))
        n_obj = 2 * int(b0["features"].shape[-1])
    net = build_picture_network(str(hc.get("model", "gru")), 6, n_obj,
                                len(bands) if use_img else 0, len(names)).to(device)  # fmt: skip
    opt = torch.optim.AdamW(net.parameters(), lr=float(hc.get("lr", 1e-3)), weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)

    def run(ld, train: bool, real_src: str | None = None):
        net.train(train)
        ys, ps = [], []
        for b in ld:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            y = lab[b["class"].long()]
            x, mask, obj, img, ok = inputs(b, real_src)
            keep = (y >= 0) & ok
            if not keep.any():
                continue
            with torch.set_grad_enabled(train):
                out = net(x[keep], mask[keep], None if obj is None else obj[keep],
                          None if img is None else img[keep])  # fmt: skip
                if train:
                    loss = lossf(out, y[keep])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            ys.append(y[keep].cpu().numpy())
            ps.append(out.argmax(-1).detach().cpu().numpy())
        return np.concatenate(ys), np.concatenate(ps)

    best, best_state, bad, epoch = -1.0, None, 0, 0
    for epoch in range(int(hc.get("epochs", 100))):
        tr.set_epoch(epoch)
        run(tr, True)
        yv, pv = run(va, False)
        ba = scores(yv, pv)["balanced_accuracy"]
        if ba > best:
            best, bad = ba, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(hc.get("patience", 8)):
                break
    net.load_state_dict(best_state)
    nm = np.array(names)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if real is None:
        y, p = run(loader("test", False), False)
        out["test"] = (nm[y], nm[p])
    else:
        te = loader("test", False, with_real=True)
        ys, ps = run(te, False, real_src=real[0])  # objects with a good real stamp
        out["test_real"] = (nm[ys], nm[ps])
        # the same objects with simulated pictures: score only those with a good real stamp
        net.eval()
        yy, pp = [], []
        for b in te:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            y = lab[b["class"].long()]
            x, mask, obj, img, _ = inputs(b)
            _, ok = _images(b, survey, real[0])
            keep = (y >= 0) & ok
            if not keep.any():
                continue
            with torch.no_grad():
                o = net(x[keep], mask[keep], None if obj is None else obj[keep], img[keep])
            yy.append(y[keep].cpu().numpy())
            pp.append(o.argmax(-1).cpu().numpy())
        out["test_sim"] = (nm[np.concatenate(yy)], nm[np.concatenate(pp)])
    logger.info("T12 %s %s %s seed %d: best val %.3f, %d epochs", level, variant, survey, seed,
                best, epoch + 1)  # fmt: skip
    return out


def run_host_pictures(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T12 (and T12b) and write the report to ``<run_dir>/T12``.

    Parameters
    ----------
    cfg : dict
        Run settings (``host_pictures`` section).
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
    hc = dict(cfg.get("host_pictures") or {})
    hc["_train_dataset"] = cfg["train"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and hc.get("gpu_memory_gb"):
        frac = (
            float(hc["gpu_memory_gb"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.cuda.set_per_process_memory_fraction(min(frac, 1.0))
    ex = make_export(cfg, paths)
    seeds = [int(s) for s in hc.get("seeds", [0, 1, 2])]
    levels = list(hc.get("levels", ["fine", "broad"]))
    survey, bands = str(hc.get("survey", "LSST")), list(hc.get("bands", ["g", "r", "i"]))
    rb = hc.get("real") or {}
    real_on = bool(rb.get("source"))
    steps = Steps("T12", len(levels) * len(seeds) * (len(VARIANTS) + int(real_on)))
    rows: list[dict] = []
    confusion: list[dict] = []
    for level in levels:
        for seed in seeds:
            for variant in VARIANTS:
                steps(f"{level} {variant} seed {seed}")
                res = train_and_predict(ex, level, variant, seed, cmap, hc, dev, survey, bands)
                lab = {"level": level, "variant": variant, "pictures": survey, "test": "simulated"}
                yt, yp = res["test"]
                rows.append({**lab, "seed": seed, "n_test": len(yt), **scores(yt, yp)})
                if seed == seeds[0]:
                    confusion += confusion_rows(yt, yp, lab)
            if real_on:
                steps(f"{level} T12b seed {seed}")
                rsv, rbands = (
                    str(rb.get("survey", "DECAM")),
                    list(rb.get("bands", ["g", "r", "z"])),
                )
                res = train_and_predict(ex, level, "lc+cat+img", seed, cmap, hc, dev, rsv, rbands,
                                        real=(str(rb["source"]), rbands))  # fmt: skip
                for key, test in (("test_sim", "simulated"), ("test_real", str(rb["source"]))):
                    yt, yp = res[key]
                    lab = {"level": level, "variant": "lc+cat+img", "pictures": rsv, "test": test}
                    rows.append({**lab, "seed": seed, "n_test": len(yt), **scores(yt, yp)})
    return write_report(cfg, rows, confusion)


def write_report(cfg: dict, rows: list[dict], confusion: list[dict] | None = None) -> Path:
    """Write T12's report.

    Parameters
    ----------
    cfg : dict
        Run settings.
    rows : list of dict
        One row per (level, variant, pictures, test, seed) with its scores.
    confusion : list of dict, optional
        Confusion counts of the first seed.

    Returns
    -------
    Path
        The report file.
    """
    res = pd.DataFrame(rows)
    keys = ["level", "variant", "pictures", "test"]
    summ = res.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summ.columns = ["_".join(map(str, c)) for c in summ.columns]
    summ = summ.reset_index()
    rep = Report(Path(cfg["run_dir"]) / "T12", "T12: host pictures", cfg)
    rep.section(
        "How to read this",
        "Inside elynx only (ELAsTiCC has no host pictures). The same test objects, split by host "
        "picture so no picture is in both training and test. `lc`: the light curve only (T4's "
        "network); `lc+cat`: plus the host catalogue values (photo-z, magnitudes, separation); "
        "`lc+cat+img`: plus a small convolutional network on the host's simulated reference "
        "image. T12b (rows with `test` = a real source): trained with simulated pictures of that "
        "survey, scored on the same objects with simulated pictures and with the real stamps; "
        "only objects with a good real stamp in every band. Means and spreads over seeds.",
    )
    sel = summ[summ["test"] == "simulated"]
    ba = sel[sel["pictures"] == str((cfg.get("host_pictures") or {}).get("survey", "LSST"))]
    if len(ba):
        piv = ba.pivot_table(index="level", columns="variant", values="balanced_accuracy_mean")
        rep.section("Balanced accuracy by version", "Mean over seeds.")
        rep.table(piv)
    real = summ[summ["pictures"] != str((cfg.get("host_pictures") or {}).get("survey", "LSST"))]
    if len(real):
        rep.section("T12b: simulated against real pictures", "Same network, same objects.")
        rep.table(real.pivot_table(index="level", columns="test",
                                   values="balanced_accuracy_mean"))  # fmt: skip
    rep.section("All runs")
    rep.table(summ.set_index("level"))
    rep.add_numbers("runs", rows)
    rep.add_numbers("confusion", confusion or [])
    path = rep.write()
    logger.info("T12 report: %s", path)
    return path
