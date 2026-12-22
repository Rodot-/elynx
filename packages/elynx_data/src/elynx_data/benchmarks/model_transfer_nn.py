"""T10 with networks (issue #139): T4's GRU, trained without one family of models.

The same question as :mod:`.model_transfer`, with the light-curve points instead of features:

- **Data:** T4's exports of the T3 subsample (LSST points; each export split per model into train
  70%, val 10% and test 20%). Labels are the broad classes ELAsTiCC has, as in T4's ``broad``
  level.
- **Folds:** family-out only (the run file's families; a family with at least two models of a
  broad class that has other models too), to keep GPU time down.
- **Per fold:** a network trained without the family's objects (train and val) is compared with
  one trained with everything (one per seed and training side), on the test split.
- **Settings:** ``elynx`` (trained and tested on elynx), ``cross`` (the same elynx-trained
  networks, tested on ELAsTiCC's objects of the held-out models: the test split of ELAsTiCC's
  export) and ``elasticc`` (trained and tested on ELAsTiCC, with its models named as in elynx).

The report is written to ``<run_dir>/T10nn`` in T10's layout.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from .classes import BenchClassMap
from .classify import scores
from .model_transfer import _score_fold, folds, write_report
from .progress import Steps
from .sequence import _Encoder, _label_table, _names, build_network, make_exports

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "settings": ["elynx", "elasticc", "cross"],
    "models": ["gru"],
    "seeds": [0],
    "epochs": 100,
    "patience": 8,
    "batch_size": 128,
    "lr": 0.001,
    "gpu_memory_gb": 8,
}


def _export_models(export_dir: Path, side: str, cmap: BenchClassMap) -> np.ndarray:
    """The model name of each export class, in elynx's naming (ELAsTiCC's shared ones mapped)."""
    import json

    labels = json.loads((Path(export_dir) / "manifest.json").read_text())["class_map"]["labels"]
    if side == "elasticc":
        to_elynx = cmap.elasticc_to_elynx()
        return np.array([to_elynx.get(m, m) for m in labels], dtype=object)
    return np.array(labels, dtype=object)


def train_predict(
    train_dir: Path, side: str, held: list[str], tests: dict[str, tuple[Path, str]], kind: str,
    seed: int, cmap: BenchClassMap, sc: dict, device: Any,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:  # fmt: skip
    """Train one broad-class network without the ``held`` models; predict each test split.

    Parameters
    ----------
    train_dir : Path
        Export to train on (``train`` split; ``val`` for early stopping).
    side : {"elynx", "elasticc"}
    held : list of str
        Models (elynx names) left out of training and validation (empty: none).
    tests : dict
        Name -> (export folder, side); the ``test`` split of each is predicted.
    kind : str
        Network (``gru`` or ``transformer``).
    seed : int
    cmap : BenchClassMap
    sc : dict
        Training settings (epochs, patience, batch size, learning rate).
    device : torch.device

    Returns
    -------
    dict
        Name -> (true broad classes, predicted broad classes, models), one entry per test object.
    """
    import torch

    from ..torch_data import make_loader

    torch.manual_seed(seed)
    names = _names(cmap, "broad")
    full = _label_table(train_dir, side, "broad", cmap, names)
    fit = full.copy()
    fit[np.isin(_export_models(train_dir, side, cmap), held)] = -1  # never seen in training
    lab = torch.as_tensor(fit, device=device)
    enc = _Encoder(train_dir, device)
    tr = make_loader(train_dir, "train", batch_size=int(sc["batch_size"]), in_memory=True,
                     seed=seed)  # fmt: skip
    va = make_loader(train_dir, "val", batch_size=1024, in_memory=True)
    counts = torch.zeros(len(names), device=device)
    for b in tr:
        y = lab[b["class"].long().to(device)]
        counts += torch.bincount(y[y >= 0], minlength=len(names)).float()
    weight = (counts.sum() / counts.clamp(min=1) / len(names)).clamp(max=50)
    net = build_network(kind, 6, 0, len(names)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc["lr"]), weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=weight)

    def run(loader: Any, table: Any, train: bool, encoder: Any) -> tuple:
        net.train(train)
        ys, ps, cs = [], [], []
        for b in loader:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
            cls = b["class"].long()
            y = table[cls]
            keep = y >= 0
            if not keep.any():
                continue
            x, mask, _ = encoder(b, False)
            with torch.set_grad_enabled(train):
                out = net(x[keep], mask[keep], None)
                if train:
                    loss = lossf(out, y[keep])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            ys.append(y[keep].cpu().numpy())
            ps.append(out.argmax(-1).detach().cpu().numpy())
            cs.append(cls[keep].cpu().numpy())
        if not ys:
            return np.array([], int), np.array([], int), np.array([], int)
        return np.concatenate(ys), np.concatenate(ps), np.concatenate(cs)

    best, best_state, bad, epoch = -1.0, None, 0, 0
    for epoch in range(int(sc["epochs"])):
        tr.set_epoch(epoch)
        run(tr, lab, True, enc)
        yv, pv, _ = run(va, lab, False, enc)
        ba = scores(yv, pv)["balanced_accuracy"]
        if ba > best:
            best, bad = ba, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= int(sc["patience"]):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    out = {}
    for name, (d, s) in tests.items():
        table = torch.as_tensor(_label_table(d, s, "broad", cmap, names), device=device)
        y, p, c = run(make_loader(d, "test", batch_size=1024, in_memory=True), table, False,
                      enc if d == train_dir else _Encoder(d, device))  # fmt: skip
        out[name] = (np.array(names)[y], np.array(names)[p], _export_models(d, s, cmap)[c])
    logger.info("T10nn %s %s without %s seed %d: best val %.3f, %d epochs", side, kind,
                "+".join(held) or "nothing", seed, best, epoch + 1)  # fmt: skip
    return out


def run_model_transfer_nn(
    cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None
) -> Path:
    """Run T10 with networks and write its report to ``<run_dir>/T10nn``.

    Parameters
    ----------
    cfg : dict
        Run settings (``model_transfer_nn`` section; families from ``model_transfer``; the
        exports' settings from ``sequence``).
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
    sc = {**DEFAULTS, **(cfg.get("model_transfer_nn") or {})}
    families = (cfg.get("model_transfer") or {}).get("families") or {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and sc.get("gpu_memory_gb"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(float(sc["gpu_memory_gb"]) * 2**30 / total, 1.0)
        )
    ex = make_exports(cfg, paths)
    elasticc_groups = {g for g, m in cmap.groups.items() if m["elasticc"]}
    plan = []  # (training side, settings it serves, folds)
    for side in ("elynx", "elasticc"):
        serves = [s for s in sc["settings"] if (s == "elasticc") == (side == "elasticc")]
        if not serves:
            continue
        present = set(_export_models(ex[side], side, cmap))
        groups = {m: g for m, g in cmap.group_of("elynx").items()
                  if m in present and g in elasticc_groups}  # fmt: skip
        plan.append((side, serves, folds(groups, families, ["family"])))
    steps = Steps("T10nn", sum((1 + len(f)) * len(sc["models"]) * len(sc["seeds"])
                               for _, _, f in plan))  # fmt: skip
    rows: list[dict] = []
    for side, serves, fds in plan:
        tests = {s: (ex["elasticc"] if s != "elynx" else ex["elynx"],
                     "elasticc" if s != "elynx" else "elynx") for s in serves}  # fmt: skip
        for kind in sc["models"]:
            for seed in [int(s) for s in sc["seeds"]]:
                steps(f"{side} {kind} seed {seed}: everything")
                base = train_predict(ex[side], side, [], tests, kind, seed, cmap, sc, dev)
                for fd in fds:
                    steps(f"{side} {kind} seed {seed}: without {fd['name']} ({fd['group']})")
                    out = train_predict(ex[side], side, fd["held"], tests, kind, seed, cmap, sc,
                                        dev)  # fmt: skip
                    for setting in serves:
                        y, p_out, models = out[setting]
                        _, p_in, _ = base[setting]
                        if not np.isin(models, fd["held"]).any():
                            continue  # nothing of this family on that side
                        r = _score_fold(fd, p_out, p_in, y, models, np.ones(len(y), bool))
                        rows.append({"window": "all", "setting": setting, "unit": fd["unit"],
                                     "held_out": fd["name"], "group": fd["group"],
                                     "models": "+".join(fd["held"]), "model": kind, "seed": seed,
                                     **r})  # fmt: skip
    return write_report(cfg, rows, folder="T10nn", title="T10nn: model transfer with networks")
