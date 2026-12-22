"""T4 (issue #83): classify from the light-curve points with small neural networks.

The same objects, labels, runs and scores as T3, with networks instead of features:

- **Data:** the T3 subsample of each side, exported with :mod:`elynx_data`'s own tools (one export
  per side; split per class into train 70%, val 10% and test 20%), with LSST points only. Each
  object's label is its model; it is mapped to the 21 shared classes or the 11 groups when
  training, as in T3 (for the groups, elynx trains on all members).
- **Inputs per point:** time since the first detection, the band's log pivot wavelength and
  relative width (from the survey card, so a network can read any survey's bands), asinh-scaled
  flux and error, and S/N. A second variant adds the host photo-z and its error.
- **Networks:** a GRU (2 x 64) and a small transformer (4 layers, 4 heads, width 64, sine time
  encoding), each with mean + max pooling and a linear head; class-balanced cross-entropy; early
  stopping on the training side's validation split (never on ELAsTiCC for elynx-trained models).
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
from .classify import scores
from .progress import Steps
from .report import Report
from .stored import Predictions, confusion_rows

logger = logging.getLogger(__name__)

SIDES = ("elynx", "elasticc")


def make_exports(
    cfg: dict,
    paths: dict[str, str],
    force: bool = False,
    folder_name: str = "exports",
    points: list[str] | None = None,
    truth_sides: tuple[str, ...] = (),
) -> dict[str, Path]:
    """Export the T3 subsample of each side for the networks.

    Parameters
    ----------
    cfg : dict
        Run settings (``sequence`` section).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features` (they list
        the subsample).
    force : bool
        Remake existing exports.
    folder_name : str, default "exports"
        Folder under the run folder (one export per side inside it).
    points : list of str, optional
        Point columns (default: time, flux, flux_err, band).
    truth_sides : tuple of str
        Sides that also get the noiseless flux (``true_flux``; only elynx has it).

    Returns
    -------
    dict
        Side -> export folder.
    """
    from ..catalog import Catalog
    from ..classmap import ClassMap
    from ..export import export
    from ..prepare import Prepare
    from ..splits import Split

    sc = cfg.get("sequence") or {}
    out = {}
    for side, ds in zip(SIDES, (cfg["train"], cfg["tests"]["elasticc"]), strict=True):
        folder = Path(cfg["run_dir"]) / folder_name / side
        out[side] = folder
        if (folder / "manifest.json").exists() and not force:
            continue
        sub = pd.read_parquet(paths[side], columns=["DATASET", "MODEL", "SNID"])
        sub["SNID"] = sub["SNID"].astype(str)
        cat = Catalog.open(ds, columns=["HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR"])
        keys = cat.table[["DATASET", "MODEL", "SNID"]].astype({"SNID": str})
        keep = keys.merge(sub.assign(_k=1), how="left", on=["DATASET", "MODEL", "SNID"])["_k"]
        cat = cat._subset(keep.notna().to_numpy())
        rng = np.random.default_rng(int(sc.get("split_seed", 0)))
        parts = []
        for _, t in cat.table.groupby("MODEL"):
            t = t[["DATASET", "SNID", "MODEL"]].sample(frac=1, random_state=rng)
            n = len(t)
            n_test, n_val = int(round(0.2 * n)), int(round(0.1 * n))
            lab = ["test"] * n_test + ["val"] * n_val + ["train"] * (n - n_test - n_val)
            parts.append(t.assign(split=lab))
        split = Split.from_table(pd.concat(parts, ignore_index=True), cat)
        models = sorted(cat.table["MODEL"].unique())
        cmap = ClassMap(f"models_{side}", {m: [m] for m in models})
        pts = list(points or ["time", "flux", "flux_err", "band"])
        truth = side in truth_sides
        prep = Prepare(
            points=pts + (["true_flux"] if truth else []),
            allow_truth=truth,
            objects=["photoz"],
            surveys=["LSST"],
            window=None,
            anchor="first_detection",
            max_points=int(sc.get("max_points", 400)),
            shorten="even",
            targets=["class"],
            classes=cmap,
            band_features=["curve_summary"],
        )
        export(cat, split, prep, folder, overwrite=True, log=logger.info)
    return out


class _Encoder:
    """Turns a padded batch into network inputs (built once per export)."""

    def __init__(self, export_dir: Path, device: Any):
        import torch

        from ..encodings import band_table
        from ..torch_data import make_loader

        loader = make_loader(export_dir, "val", batch_size=8)
        bands, present, names = band_table(loader)
        keep = [names.index("log10_pivot_A"), names.index("width_over_pivot")]
        b = torch.as_tensor(np.nan_to_num(np.asarray(bands)[:, keep]), dtype=torch.float32)
        # band_table standardizes by default, so this extra shift and scale act on already
        # standardized values; the network's first (linear) layer absorbs them either way.
        b[:, 0] = (b[:, 0] - 3.8) / 0.3
        b[:, 1] = b[:, 1] * 5.0
        self.bands = b.to(device)

    def __call__(self, batch: dict, use_photoz: bool) -> tuple[Any, Any, Any]:
        import torch

        t = batch["time"].float()
        f, e = batch["flux"].float(), batch["flux_err"].float()
        mask = batch["mask"].bool()
        band = self.bands[batch["band"].long().clamp(min=0)]
        x = torch.stack(
            [
                t / 100.0,
                torch.asinh(f / 100.0),
                torch.asinh(e / 100.0),
                torch.asinh(f / e.clamp(min=1e-3)) / 3.0,
            ],
            dim=-1,
        )
        x = torch.cat([x, band], dim=-1) * mask[..., None]
        obj = None
        if use_photoz:
            feats = batch["features"].float()
            fm = batch["features_mask"].float()
            obj = torch.nan_to_num(torch.cat([feats, fm], dim=-1))
        return x, mask, obj


def build_network(kind: str, n_in: int, n_obj: int, n_out: int) -> Any:
    """A GRU (``gru``) or small transformer (``transformer``) classifier.

    Parameters
    ----------
    kind : {"gru", "transformer"}
    n_in : int
        Inputs per point.
    n_obj : int
        Inputs per object (0 for none).
    n_out : int
        Classes.

    Returns
    -------
    torch.nn.Module
        Called as ``net(x, mask, obj)`` with x [B, L, n_in], mask [B, L], obj [B, n_obj] or None.
    """
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = 64
            self.kind = kind
            self.inp = nn.Linear(n_in, w)
            self.body: nn.Module
            if kind == "gru":
                self.body = nn.GRU(w, w, num_layers=2, batch_first=True, dropout=0.1)
            elif kind == "transformer":
                layer = nn.TransformerEncoderLayer(w, 4, 2 * w, dropout=0.1, batch_first=True)
                self.body = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
                self.freq = nn.Parameter(
                    torch.exp(torch.linspace(math.log(1 / 300), math.log(1 / 0.3), w // 2)),
                    requires_grad=False,
                )
            else:
                raise ValueError(f"unknown network {kind!r}")
            self.obj = nn.Linear(n_obj, w) if n_obj else None
            self.head = nn.Sequential(nn.Linear(2 * w + (w if n_obj else 0), w), nn.ReLU(),
                                      nn.Linear(w, n_out))  # fmt: skip

        def forward(self, x, mask, obj=None):
            return self.head(self.embed(x, mask, obj))

        def embed(self, x, mask, obj=None):
            """The pooled representation the classifier head reads (T9 distances)."""
            h = self.inp(x)
            if self.kind == "gru":
                h, _ = self.body(h)
            else:
                t = x[..., :1] * 100.0  # days
                ang = t * self.freq
                h = h + torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
                h = self.body(h, src_key_padding_mask=~mask)
            m = mask[..., None].float()
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
            mx = h.masked_fill(~mask[..., None], -1e4).max(1).values
            z = [mean, mx]
            if self.obj is not None and obj is not None:
                z.append(torch.relu(self.obj(obj)))
            return torch.cat(z, dim=-1)

    return Net()


def _label_table(export_dir: Path, side: str, level: str, cmap: BenchClassMap, names: list[str]):
    """Index of each export class (model) in ``names`` (-1: not used)."""
    man = json.loads((Path(export_dir) / "manifest.json").read_text())
    models = man["class_map"]["labels"]
    out = []
    for m in models:
        if level == "fine":
            lab = cmap.elasticc_to_elynx().get(m, "") if side == "elasticc" else (
                m if m in cmap.shared else "")  # fmt: skip
        else:
            lab = cmap.group_of(side).get(m, "")
        out.append(names.index(lab) if lab in names else -1)
    return np.array(out)


def _names(cmap: BenchClassMap, level: str) -> list[str]:
    if level == "fine":
        return sorted(cmap.shared)
    return sorted(g for g, m in cmap.groups.items() if m["elasticc"])


def train_and_predict(
    train_dir: Path,
    test_dirs: dict[str, tuple[Path, str]],
    level: str,
    side: str,
    kind: str,
    use_photoz: bool,
    seed: int,
    cmap: BenchClassMap,
    sc: dict,
    device: Any,
    save_to: Path | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
    """Train one network on one export and predict the test split of others.

    Parameters
    ----------
    train_dir : Path
        Export to train on (its ``train`` split; ``val`` for early stopping).
    test_dirs : dict
        Name -> (export folder, side); the ``test`` split of each is predicted.
    level : {"fine", "broad"}
    side : {"elynx", "elasticc"}
        The training export's side.
    kind : {"gru", "transformer"}
    use_photoz : bool
    seed : int
    cmap : BenchClassMap
    sc : dict
        ``sequence`` settings (epochs, patience, batch size, learning rate).
    device : torch.device
    save_to : Path, optional
        Save the trained network here (weights and settings; T9 loads it).

    Returns
    -------
    dict
        Name -> (true labels, predicted labels, objects), labels as class names; ``objects`` has
        ``DATASET``, ``MODEL``, ``SNID`` and ``p_max`` (the predicted class's probability) of each
        test object, in the same order.
    """
    import torch

    from ..torch_data import make_loader

    torch.manual_seed(seed)
    names = _names(cmap, level)
    lab = torch.as_tensor(_label_table(train_dir, side, level, cmap, names), device=device)
    enc = _Encoder(train_dir, device)
    bs = int(sc.get("batch_size", 256))
    tr = make_loader(train_dir, "train", batch_size=bs, in_memory=True, seed=seed)
    ebs = int(sc.get("eval_batch_size", 1024))
    va = make_loader(train_dir, "val", batch_size=ebs, in_memory=True)

    def labels_of(batch, table):
        return table[batch["class"].long().to(device)]

    # class weights from the training labels
    counts = torch.zeros(len(names), device=device)
    for b in tr:
        y = labels_of(b, lab)
        y = y[y >= 0]
        counts += torch.bincount(y, minlength=len(names)).float()
    weight = (counts.sum() / counts.clamp(min=1) / len(names)).clamp(max=50)
    n_obj = 4 if use_photoz else 0
    net = build_network(kind, 6, n_obj, len(names)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc.get("lr", 1e-3)), weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)
    best, best_state, bad, epoch = -1.0, None, 0, 0

    def run(loader, table, train, enc, collect=None):
        net.train(train)
        ys, ps = [], []
        for b in loader:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            y = labels_of(b, table)
            keep = y >= 0
            if not keep.any():
                continue
            x, mask, obj = enc(b, use_photoz)
            with torch.set_grad_enabled(train):
                out = net(x[keep], mask[keep], None if obj is None else obj[keep])
                if train:
                    loss = lossf(out, y[keep])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            ys.append(y[keep].cpu().numpy())
            ps.append(out.argmax(-1).detach().cpu().numpy())
            if collect is not None:
                k = keep.cpu().numpy()
                collect["index"].append(b["index"].cpu().numpy()[k])
                collect["cls"].append(b["class"].long().cpu().numpy()[k])
                prob = torch.softmax(out.detach(), -1).max(-1).values
                collect["p_max"].append(prob.cpu().numpy())
        return np.concatenate(ys), np.concatenate(ps)

    for epoch in range(int(sc.get("epochs", 100))):
        tr.set_epoch(epoch)
        run(tr, lab, True, enc)
        yv, pv = run(va, lab, False, enc)
        ba = scores(yv, pv)["balanced_accuracy"]
        if ba > best:
            best, bad = ba, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(sc.get("patience", 8)):
                break
    net.load_state_dict(best_state)
    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": net.state_dict(), "kind": kind, "level": level,
                    "use_photoz": use_photoz, "names": names, "n_in": 6, "n_obj": n_obj,
                    "seed": seed, "side": side}, save_to)  # fmt: skip
    out = {}
    for name, (d, s) in test_dirs.items():
        table = torch.as_tensor(_label_table(d, s, level, cmap, names), device=device)
        te = make_loader(d, "test", batch_size=ebs, in_memory=True)
        got: dict[str, list] = {"index": [], "cls": [], "p_max": []}
        y, p = run(te, table, False, enc if d == train_dir else _Encoder(d, device), got)
        keys = te.dataset.keys(np.concatenate(got["index"]))
        models = json.loads((Path(d) / "manifest.json").read_text())["class_map"]["labels"]
        objs = pd.DataFrame({
            "DATASET": [k[0] for k in keys], "SNID": [str(k[1]) for k in keys],
            "MODEL": np.array(models)[np.concatenate(got["cls"])],
            "p_max": np.concatenate(got["p_max"]),
        })  # fmt: skip
        out[name] = (np.array(names)[y], np.array(names)[p], objs)
    logger.info("T4 %s %s %s photoz=%s seed %d: best val %.3f, %d epochs", side, level, kind,
                use_photoz, seed, best, epoch + 1)  # fmt: skip
    return out


def network_path(folder: Path, level: str, kind: str, use_photoz: bool) -> Path:
    """File of one saved T4 network trained on elynx."""
    return Path(folder) / f"{level}_{kind}_{'lc+photoz' if use_photoz else 'lc'}.pt"


def run_sequence(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T4 and write its report to ``<run_dir>/T4``.

    Parameters
    ----------
    cfg : dict
        Run settings (``sequence`` section).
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
    sc = cfg.get("sequence") or {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and sc.get("gpu_memory_gb"):
        frac = (
            float(sc["gpu_memory_gb"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.cuda.set_per_process_memory_fraction(min(frac, 1.0))
    ex = make_exports(cfg, paths)
    tests = {"elynx": (ex["elynx"], "elynx"), "elasticc": (ex["elasticc"], "elasticc")}
    rows: list[dict] = []
    confusion: list[dict] = []
    preds = Predictions(Path(cfg["run_dir"]) / "T4")
    photoz = [False, True] if sc.get("host_features", True) else [False]
    n_seeds = len(sc.get("seeds", [0, 1, 2]))
    steps = Steps("T4", 2 * len(sc.get("models", ["gru", "transformer"])) * len(photoz) * n_seeds)
    for level in ("fine", "broad"):
        for kind in sc.get("models", ["gru", "transformer"]):
            for use_photoz in photoz:
                for seed in [int(s) for s in sc.get("seeds", [0, 1, 2])]:
                    steps(f"{level} {kind}{' +photo-z' if use_photoz else ''} seed {seed}")
                    common = dict(level=level, kind=kind, use_photoz=use_photoz, seed=seed,
                                  cmap=cmap, sc=sc, device=dev)  # fmt: skip
                    save = None
                    if sc.get("save_models", True) and seed == int(sc.get("seeds", [0])[0]):
                        save = network_path(Path(cfg["run_dir"]) / "T4" / "models", level, kind,
                                            use_photoz)  # fmt: skip
                    pa = train_and_predict(ex["elynx"], tests, side="elynx", save_to=save,
                                           **common)  # fmt: skip
                    pb = train_and_predict(ex["elasticc"], {"elasticc": tests["elasticc"]},
                                           side="elasticc", **common)  # fmt: skip
                    runs = {"transfer": pa["elasticc"], "elynx": pa["elynx"],
                            "upper": pb["elasticc"]}  # fmt: skip
                    first = seed == int(sc.get("seeds", [0])[0])
                    for rn, (yt, yp, objs) in runs.items():
                        lab = {
                            "level": level,
                            "model": kind,
                            "features": "lc+photoz" if use_photoz else "lc",
                            "run": rn,
                        }
                        rows.append({**lab, "seed": seed, **scores(yt, yp)})  # fmt: skip
                        if first:
                            confusion += confusion_rows(yt, yp, lab)
                            preds.add(lab, objs, yt, yp, objs["p_max"])
    preds.write()
    n_classes = {lv: len(_names(cmap, lv)) for lv in ("fine", "broad")}
    return write_report(cfg, rows, n_classes, confusion)


def write_report(
    cfg: dict, rows: list[dict], n_classes: dict[str, int], confusion: list[dict] | None = None
) -> Path:
    """Write T4's report from its runs.

    Parameters
    ----------
    cfg : dict
        Run settings.
    rows : list of dict
        One row per (level, model, features, run, seed) with its scores.
    n_classes : dict
        Level -> number of classes (guessing scores 1 / n in balanced accuracy).
    confusion : list of dict, optional
        Confusion counts of the first seed (:func:`~.stored.confusion_rows`).

    Returns
    -------
    Path
        The report file.
    """
    res = pd.DataFrame(rows)
    keys = ["level", "model", "features", "run"]
    summ = res.drop(columns="seed").groupby(keys).agg(["mean", "std"])
    summ.columns = ["_".join(map(str, c)) for c in summ.columns]
    summ = summ.reset_index()
    ba = summ.pivot_table(index=keys[:3], columns="run", values="balanced_accuracy_mean")
    guess = np.array([1.0 / n_classes[lv] for lv in ba.index.get_level_values("level")])
    ba["guess"] = guess
    ba["gap_closed"] = (ba["transfer"] - guess) / (ba["upper"] - guess)
    rep = Report(Path(cfg["run_dir"]) / "T4", "T4: classification from light curves", cfg)
    rep.section(
        "How to read this",
        "As T3, with small neural networks reading the points: `transfer` trained on elynx and "
        "tested on ELAsTiCC's test split; `elynx` trained and tested on elynx; `upper` trained "
        "and tested on ELAsTiCC. Balanced accuracy is the mean recall over classes. Means and "
        "spreads over seeds.",
    )
    rep.section(
        "Balanced accuracy and gap closed",
        "`guess` is 1 / number of classes, what guessing scores in balanced accuracy. "
        "`gap_closed` = (transfer - guess) / (upper - guess), as in T3.",
    )
    rep.table(ba.reset_index().set_index("level"))
    rep.section("All runs")
    rep.table(summ.set_index("level"))
    rep.add_numbers("runs", rows)
    rep.add_numbers("confusion", confusion or [])
    path = rep.write()
    logger.info("T4 report: %s", path)
    return path
