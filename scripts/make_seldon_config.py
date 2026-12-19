#!/usr/bin/env python
"""Write a SELDON training config for elynx data.

SELDON (https://github.com/skai-institute/seldon) trains from one YAML file: a ``dataset``
section for its ``FlexibleLightCurveDataLoader``, a ``model_params`` section, an ``exp_params``
section with the loss weights, and ``trainer_params``. This script starts from one of SELDON's own
configs (by default ``TAE/configs/ModularSELDON.yaml`` in a SELDON checkout) and replaces what
depends on our data:

- **Data files:** ``lightcurve_path`` becomes the Parquet file(s) written by
  ``scripts/to_seldon_parquet.py`` (use ``--band-names survey``).
- **Classes:** SELDON reads our model names (column ``ELASTICC_class``) and turns them into its
  class names with ``class_mapping``. Our 40 model names are added to SELDON's own mapping (see
  ``ELYNX_TO_SELDON``); ``class_filter`` and the model's ``num_classes`` become the classes in
  the data. ``--classes model`` keeps one class per model instead.
- **Bands:** every survey and band gets its own number and its own filter curve, taken from the
  survey cards (built-in cards, plus the made-up surveys' cards in the dataset folders given with
  ``--cards-from``). The curves are written to ``<out>/bands/`` and both the data loader and the
  model's band embedding use them (``BandIndexMap(mode="files")``). So made-up surveys work too.
  The map's names are lower case (``lsst_g``), because SELDON's loader lower-cases every band name
  before looking it up.
- **Loss weights** (``--preset``):

  - ``jepa``: ``lejepa_weight`` 1, every other weight 0, 4 views, batch size 32.
  - ``autoencoder``: 1 view; reconstruction 1, ELBO 0.005, energy 0.005, redshift 1 (the values
    in SELDON's own comments); I2SB and JEPA 0; ``preprocess_reconstruction_loss`` on (the
    reconstruction loss is taken on the approximate log of the flux); batch size 16.

  Both fit in 4 GB of GPU memory with ModularSELDON (3.7 and 3.3 GB on an RTX 2080; the
  autoencoder needs 5.3 GB at batch size 32).

- **Training:** batch size, number of steps, learning rate and warm-up, number of workers and the
  log folder. Everything else is SELDON's.

Example::

    python scripts/to_seldon_parquet.py ELYNX_TRAIN_03_dev -o dev.parquet \\
        --surveys LSST,ZTF,PS1,DECAM,ROMAN,JWST,EUCLID --band-names survey
    python scripts/make_seldon_config.py --seldon ~/seldon --data dev.parquet \\
        --preset jepa --out runs/jepa
    cd ~/seldon && OMP_NUM_THREADS=2 python train.py --config-path runs/jepa --config-name config

The config is written as ``<out>/config.yaml`` (with ``<out>/bands/``); paths in it are absolute.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

# Our model names -> SELDON's class names (the names in SELDON's ModularSELDON class_filter;
# GRB and FBOT are new). SELDON itself maps 91bg-like, Ibn and Icn objects into SNIa and SNIb/c.
ELYNX_TO_SELDON: dict[str, str] = {
    "SNIa-SALT2": "SNIa", "SNIa-SALT3": "SNIa", "SNIa-BayeSN": "SNIa", "SNIa-Hsiao": "SNIa",
    "SNIa-Lensed": "SNIa", "SNIa-91T-Nugent": "SNIa", "SNIa-91bg": "SNIa",
    "SNIa-91bg-Nugent": "SNIa", "SNIa-03fg": "SNIa", "SNIa-CSM": "SNIa",
    "SNIax": "SNIax",
    "SNII+HostXT_V19": "SNII", "SNII-NMF": "SNII", "SNII-Templates": "SNII",
    "SNIIP-Nugent": "SNII", "SNIIL-Nugent": "SNII",
    "SNIIn+HostXT_V19": "SNIIn", "SNIIn-MOSFIT": "SNIIn", "SNIIn-Nugent": "SNIIn",
    "SNIIb+HostXT_V19": "SNIIb", "SNIIb-ShockCooling": "SNIIb",
    "SNIb+HostXT_V19": "SNIb/c", "SNIb-Templates": "SNIb/c", "SNIc+HostXT_V19": "SNIb/c",
    "SNIc-Templates": "SNIb/c", "SNIcBL+HostXT_V19": "SNIb/c", "SNIcBL-Nugent": "SNIb/c",
    "SNIbc-Nugent": "SNIb/c", "SNIb-CSMShock": "SNIb/c", "SNIbn-CSM": "SNIb/c",
    "SNIcn-CSM": "SNIb/c",
    "SLSN-I": "SLSN", "SLSN-I-Magnetar": "SLSN", "SLSN-II-CSM": "SLSN", "SLSN-II-Magnetar": "SLSN",
    "PISN": "PISN",
    "KN_B19": "KN", "KN_K17": "KN", "KN-GW": "KN", "TDE": "TDE",
    "ILOT": "ILOT", "LRN": "ILOT", "ILRT": "ILOT", "CART": "CART",
    "GRB-Afterglow": "GRB", "FBOT-Magnetar": "FBOT", "LFBOT-Magnetar": "FBOT",
}  # fmt: skip

PRESETS: dict[str, dict] = {
    "jepa": {
        "num_views": 4,
        "batch_size": 32,  # 3.7 GB of GPU memory with ModularSELDON
        "weights": {
            "lejepa_weight": 1.0, "reconstruction_weight": 0.0, "elbo_weight": 0.0,
            "energy_weight": 0.0, "redshift_weight": 0.0, "i2sb_weight": 0.0,
        },
    },
    "autoencoder": {
        "num_views": 1,
        "batch_size": 16,  # 3.3 GB of GPU memory (5.3 GB at 32)
        "weights": {
            "lejepa_weight": 0.0, "reconstruction_weight": 1.0, "elbo_weight": 0.005,
            "energy_weight": 0.005, "redshift_weight": 1.0, "i2sb_weight": 0.0,
            # reconstruction loss on the approximate log of the flux, so it doesn't swamp the rest
            "preprocess_reconstruction_loss": True,
        },
    },
}  # fmt: skip


def data_models_and_bands(paths: list[Path]) -> tuple[list[str], list[str]]:
    """Model and band names in SELDON Parquet files (bands from the ``.bands.json`` files)."""
    models: set[str] = set()
    bands: set[str] = set()
    for p in paths:
        t = pq.read_table(p, columns=["ELASTICC_class"])
        models |= set(t.column(0).unique().to_pylist())
        bj = Path(str(p) + ".bands.json")
        if not bj.exists():
            raise SystemExit(
                f"{bj} not found: write the data with to_seldon_parquet.py --band-names survey"
            )
        bands |= set(json.loads(bj.read_text())["strings"])
    return sorted(models), sorted(bands)


def write_band_files(bands: list[str], out: Path, card_dirs: list[Path]) -> dict[str, str]:
    """Filter curve of each ``SURVEY_band`` as a file of wavelength [Angstrom] and throughput.

    SELDON's ``read_transmission_filter`` reads Angstrom unless the file name contains ``jwst``
    or ``total``, so the files are named ``band_<SURVEY>_<band>.dat`` in a folder named
    ``bands``.
    """
    from elynx_data.surveycard import SurveyCard, load_cards

    extra: dict[str, Path] = {}
    for d in card_dirs:
        for y in sorted((Path(d) / "A_CARDS").glob("*.yaml")):
            extra[y.stem.upper()] = y
    surveys = sorted({b.split("_", 1)[0] for b in bands})
    cards: dict[str, SurveyCard] = load_cards(surveys, extra)
    missing = [s for s in surveys if s not in cards]
    if missing:
        raise SystemExit(
            f"no survey card for {', '.join(missing)}; give the dataset folders with --cards-from"
        )
    folder = out / "bands"
    folder.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    lower = [b.lower() for b in bands]
    if len(set(lower)) != len(lower):
        raise SystemExit("two band names differ only in case; SELDON lower-cases band names")
    for name in bands:
        survey, band = name.split("_", 1)
        card = cards[survey]
        if band not in card.curves:
            raise SystemExit(f"survey card {survey} has no curve for band {band}")
        curve = np.asarray(card.curves[band], float)
        f = folder / f"band_{survey}_{band}.dat"
        if "jwst" in str(f) or "total" in str(f):  # SELDON would rescale the wavelengths
            raise SystemExit(f"output path {f} contains 'jwst' or 'total'; choose another --out")
        np.savetxt(f, curve, fmt="%.6g", header="wavelength_A throughput")
        files[name.lower()] = str(f.resolve())  # SELDON looks bands up lower-cased
    return files


def build_config(
    base: dict,
    data: list[Path],
    band_files: dict[str, str],
    models: list[str],
    preset: str,
    classes: str = "broad",
    batch_size: int | None = None,
    max_steps: int = 2000,
    lr: float = 3e-4,
    warmup_steps: int | None = None,
    num_workers: int = 2,
    min_points: int | None = None,
    max_points: int | None = None,
    max_length: int | None = None,
    num_views: int | None = None,
    save_dir: str | None = None,
    name: str | None = None,
) -> dict:
    """SELDON config: ``base`` with data, classes, bands, loss weights and training replaced."""
    cfg = copy.deepcopy(base)
    p = PRESETS[preset]
    ds = cfg["dataset"]["config"]
    ds["lightcurve_path"] = [str(Path(x).resolve()) for x in data]
    ds.pop("column_map", None)  # SELDON's default: ELASTICC_class -> class, the rest unchanged
    mapping = dict(ds.get("class_mapping") or {})
    if classes == "broad":
        ours = {m: ELYNX_TO_SELDON.get(m, m) for m in models}
    else:
        ours = {m: m for m in models}
    mapping.update(ours)
    ds["class_mapping"] = mapping
    targets = sorted(set(ours.values()))
    ds["class_filter"] = targets
    ds["batch_size"] = batch_size if batch_size is not None else p["batch_size"]
    ds["num_workers"] = num_workers
    ds["num_views"] = num_views if num_views is not None else p["num_views"]
    for key, v in (("min_points", min_points), ("max_points", max_points),
                   ("max_length", max_length)):  # fmt: skip
        if v is not None:
            ds[key] = v
    ds.pop("fine_tune_data", None)
    band_map = {"name": "BandIndexMap", "config": {"mode": "files", "filedict": band_files}}
    ds["band_index_map"] = band_map
    cfg["band_names"] = sorted(band_files)

    mp = cfg["model_params"]["config"]
    mp["num_classes"] = len(targets)
    try:
        emb = mp["embedder"]["config"]["band_embedding"]["config"]
    except KeyError:
        emb = None
    if emb is not None and "bandpass" in emb:
        emb["bandpass"] = copy.deepcopy(band_map)

    ex = cfg["exp_params"]["config"]
    ex.update(p["weights"])
    opt = ex.get("params", {}).get("optimizer", {}).get("config", {})
    if "optimizer_kwargs" in opt:
        opt["optimizer_kwargs"]["lr"] = lr
        opt["num_warmup_steps"] = (
            warmup_steps if warmup_steps is not None else max(1, max_steps // 10)
        )
        sch = opt.get("scheduler", {}).get("config", {})
        if "T_max" in sch:
            sch["T_max"] = max_steps
    tp = cfg["trainer_params"]
    tp["max_steps"] = max_steps
    tp["max_epochs"] = -1
    tp["log_every_n_steps"] = min(int(tp.get("log_every_n_steps", 25)), max(1, max_steps // 20))
    lp = cfg.setdefault("logging_params", {})
    if save_dir is not None:
        lp["save_dir"] = save_dir
    lp["name"] = name or f"elynx_{preset}"
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Write a SELDON training config for elynx data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Example::")[1] if __doc__ else None,
    )
    ap.add_argument(
        "--seldon", help="SELDON checkout (its TAE/configs/ModularSELDON.yaml is used)"
    )
    ap.add_argument("--base", help="SELDON config to start from (instead of --seldon)")
    ap.add_argument(
        "--data", nargs="+", required=True, help="Parquet files from to_seldon_parquet"
    )
    ap.add_argument("--cards-from", nargs="*", default=[],
                    help="dataset folders whose A_CARDS/ hold made-up survey cards")  # fmt: skip
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--out", required=True, help="folder for config.yaml and bands/")
    ap.add_argument("--classes", choices=["broad", "model"], default="broad")
    ap.add_argument("--batch-size", type=int, help="default: 32 for jepa, 16 for autoencoder")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, help="default: a tenth of --max-steps")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--num-views", type=int, help="default: 4 for jepa, 1 for autoencoder")
    ap.add_argument("--min-points", type=int)
    ap.add_argument("--max-points", type=int)
    ap.add_argument("--max-length", type=int)
    ap.add_argument("--name", help="run name for SELDON's logs (default: elynx_<preset>)")
    args = ap.parse_args(argv)

    if args.base:
        base_path = Path(args.base)
    elif args.seldon:
        base_path = Path(args.seldon) / "TAE" / "configs" / "ModularSELDON.yaml"
    else:
        ap.error("give --seldon or --base")
    base = yaml.safe_load(base_path.read_text())
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = [Path(d) for d in args.data]
    models, bands = data_models_and_bands(data)
    unknown = [m for m in models if args.classes == "broad" and m not in ELYNX_TO_SELDON]
    if unknown:
        print(f"note: no SELDON class for {', '.join(unknown)}; kept as is", file=sys.stderr)
    files = write_band_files(bands, out, [Path(c) for c in args.cards_from])
    cfg = build_config(
        base, data, files, models, args.preset, classes=args.classes,
        batch_size=args.batch_size, max_steps=args.max_steps, lr=args.lr,
        warmup_steps=args.warmup_steps, num_workers=args.num_workers,
        min_points=args.min_points, max_points=args.max_points, max_length=args.max_length,
        num_views=args.num_views, save_dir=str(out / "logs"), name=args.name,
    )  # fmt: skip
    (out / "config.yaml").write_text(
        f"# Written by elynx scripts/make_seldon_config.py from {base_path.name}\n"
        + yaml.safe_dump(cfg, sort_keys=False, width=100)
    )
    n_classes = len(cfg["dataset"]["config"]["class_filter"])
    print(
        f"{out / 'config.yaml'}: {len(models)} models -> {n_classes}"
        f" classes, {len(bands)} bands, preset {args.preset}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
