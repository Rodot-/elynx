"""A tiny dataset in the elynx folder layout, with every file type the dashboard reads."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODELS = {"SNIa-SALT3": 120, "TDE": 30, "KN_K17": 10}
NAME = "TINY_DS"


def write_tiny(root, name=NAME, seed=0):
    rng = np.random.default_rng(seed)
    ddir = root / name
    ddir.mkdir()
    (ddir / "A_DATASET.json").write_text(
        json.dumps({"genversion": name, "elynx_version": "0.9.0"})
    )
    (ddir / "A_RECIPE.yaml").write_text("steps:\n- generate: {}\n")
    (ddir / "A_HISTORY.TXT").write_text("2026-12-20 GENERATE tiny\n")
    (ddir / "A_SURVEYS").mkdir()
    (ddir / "A_SURVEYS" / "MUA001.yaml").write_text("builder: custom\n")  # a made-up survey
    snid = 1
    wave_min, wave_max = np.arange(4000, 8000, 100.0), np.arange(4100, 8100, 100.0)
    hwave = np.geomspace(1000, 50000, 50)
    for model, n in MODELS.items():
        pdir = ddir / f"{name}_{model}" / "parquet"
        pdir.mkdir(parents=True)
        for part, ids in (
            ("0001", np.arange(snid, snid + n // 2)),
            ("0002", np.arange(snid + n // 2, snid + n)),
        ):
            ids = ids.astype(str)
            m = len(ids)
            head = pd.DataFrame(
                {
                    "SNID": ids,
                    "RA": rng.uniform(0, 360, m),
                    "DEC": rng.uniform(-80, 30, m),
                    "REDSHIFT_FINAL": rng.uniform(0.01, 1, m),
                    "SIM_PEAKMJD": rng.uniform(60000, 60300, m),
                    "HOSTGAL_LOGMASS": rng.uniform(8, 11.5, m),
                    "NOBS_LSST": rng.integers(5, 200, m),
                    "NOBS_ZTF": rng.integers(0, 50, m),
                    "SIM_TYPE_NAME": model,
                }
            )
            if model == "TDE":
                head["SIM_TDE_ONLY"] = rng.uniform(size=m)  # a column only one model has
            head.to_parquet(pdir / f"{name}_{model}-{part}_HEAD.parquet", index=False)
            rows = []
            for s, t0 in zip(ids, head["SIM_PEAKMJD"], strict=True):
                for survey, band in (("LSST", "g"), ("LSST", "r"), ("ZTF", "r"), ("MUA001", "b1")):
                    t = t0 + np.arange(-30, 60, 3.0)
                    true = 1000 * np.exp(-0.5 * ((t - t0) / 15) ** 2)
                    err = np.full(len(t), 30.0)
                    flux = true + rng.normal(0, 30, len(t))
                    rows.append(
                        pd.DataFrame(
                            {
                                "MJD": t,
                                "BAND": band,
                                "SURVEY": survey,
                                "PHOTFLAG": np.where(flux / err > 5, 4096, 0).astype(np.int32),
                                "FLUXCAL": flux,
                                "FLUXCALERR": err,
                                "SIM_FLUXCAL_TRUE": true,
                                "SNID": s,
                            }
                        )
                    )
            pd.concat(rows).to_parquet(pdir / f"{name}_{model}-{part}_PHOT.parquet", index=False)
            tg = np.arange(-40, 70, 0.5)
            grid = pd.DataFrame(
                [
                    {
                        "SNID": s,
                        "SURVEY": "LSST",
                        "BAND": b,
                        "MJD_START": t0 - 40,
                        "MJD_STEP": 0.5,
                        "NGRID": len(tg),
                        "SIM_FLUXCAL_TRUE": (1000 * np.exp(-0.5 * (tg / 15) ** 2)).astype(
                            np.float32
                        ),
                    }
                    for s, t0 in zip(ids, head["SIM_PEAKMJD"], strict=True)
                    for b in "gr"
                ]
            )
            grid.to_parquet(pdir / f"{name}_{model}-{part}_TRUEGRID.parquet", index=False)
            if model == "SNIa-SALT3" and part == "0001":  # spectra for the first 3 objects
                k = len(wave_min)
                spec = pa.table(
                    {
                        "SNID": ids[:3],
                        "MJD": [60100.0] * 3,
                        "EXPTIME": [2700.0] * 3,
                        "FLUX": [rng.normal(1, 0.1, k).tolist() for _ in range(3)],
                        "FLUXERR": [[0.1] * k] * 3,
                        "SIM_FLUX_TRUE": [[1.0] * k] * 3,
                        "SIM_FLUX_HOST": [[0.2] * k] * 3,
                    }
                )
                meta = {
                    b"elynx_spectra": json.dumps(
                        {"wave_min": wave_min.tolist(), "wave_max": wave_max.tolist()}
                    ).encode()
                }
                pq.write_table(
                    spec.replace_schema_metadata(meta),
                    pdir / f"{name}_{model}-{part}_SPEC.parquet",
                )
            hs = pa.table({"SNID": ids, "FNU_UJY": [rng.uniform(1, 10, 50).tolist() for _ in ids]})
            meta = {b"elynx_hostsed": json.dumps({"wave_angstrom": hwave.tolist()}).encode()}
            pq.write_table(
                hs.replace_schema_metadata(meta), pdir / f"{name}_{model}-{part}_HOSTSED.parquet"
            )
        snid += n
    return ddir


# A 1x1 PNG, for a figure in the tiny benchmark folder.
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360f8ffff3f0005fe02fe0dd4b6"
    "e50000000049454e44ae426082"
)


def write_bench(root, name="tiny_bench"):
    """A benchmark folder like ``elynx bench`` writes: T3 (three tables) and T8 (a matrix)."""
    bdir = root / name
    t3 = bdir / "T3"
    (t3 / "figures").mkdir(parents=True)
    (t3 / "figures" / "cm.png").write_bytes(PNG)
    (t3 / "figures" / "notes.txt").write_text("not served")
    runs = []
    for window in ("all", "30d"):
        for model in ("rf", "lgbm"):
            for run, base in (("transfer", 0.2), ("elynx", 0.3), ("upper", 0.4)):
                for seed in (0, 1, 2):
                    score = base + (0.1 if model == "lgbm" else 0) + 0.01 * seed
                    score -= 0.05 if window == "30d" else 0
                    runs.append(
                        {"window": window, "model": model, "run": run, "seed": seed,
                         "balanced_accuracy": score, "macro_f1": score - 0.02}
                    )  # fmt: skip
    gap = [
        {"window": w, "level": "fine", "features": f, "model": m, "transfer": 0.2,
         "upper": 0.4, "guess": 0.05, "gap_closed": 0.5 + (0.1 if f == "lc+host" else 0)}
        for w in ("all", "30d") for f in ("lc", "lc+host") for m in ("rf", "lgbm")
    ]  # fmt: skip
    prov = {
        "created": "2026-12-15T11:23:42",
        "git": "abc1234",
        "config": {"name": name, "survey": "LSST"},
        "datasets": {
            "train": {"genversion": "TINY_DS", "folder": "/x/TINY_DS", "sha256": "ab" * 32}
        },
    }
    (t3 / "results.json").write_text(
        json.dumps(
            {
                "provenance": prov,
                "results": {
                    "runs": runs,
                    "gap_closed": gap,
                    "class_rates": {"fine": {"TDE": 3.0}},
                },
            }
        )
    )
    report = [
        "# T3: classification from features",
        "",
        "<script>alert(1)</script>",
        "",
        "| model | score |",
        "|---|---|",
        "| rf | 0.2 |",
        "",
        "![Confusion](figures/cm.png)",
    ]
    (t3 / "report.md").write_text("\n".join(report) + "\n")
    t8 = bdir / "T8"
    t8.mkdir()
    t8runs = [
        {"level": lv, "held_out": h, "train": t, "seed": s,
         "balanced_accuracy": 0.3 + 0.1 * (t == "self") + 0.01 * s}
        for lv in ("fine", "broad")
        for h in ("ZTF", "ATLAS")
        for t in ("a", "self")
        for s in (0, 1)
    ]  # fmt: skip
    (t8 / "results.json").write_text(json.dumps({"provenance": prov, "results": {"runs": t8runs}}))
    return bdir


def write_view_bench(root, name="views_bench"):
    """A benchmark folder with every table the #148 views read (T1-T3, T5-T7, T9, T10)."""
    bdir = root / name
    prov = {"created": "2026-12-21T12:00:00", "git": "abc1234", "config": {"name": name}}
    classes, models, seeds = ("TDE", "SLSN-I", "KN"), ("rf", "lgbm"), (0, 1, 2)

    def put(test, results):
        (bdir / test).mkdir(parents=True)
        (bdir / test / "results.json").write_text(
            json.dumps({"provenance": prov, "results": results})
        )

    put("T1", {"by_class": [
        {"class": c, "quantity": q, "med_a": 0.3 + i / 10, "med_b": 0.35 + i / 10, "p16_a": 0.1,
         "p84_a": 0.6 + i / 10, "p16_b": 0.15, "p84_b": 0.7, "ks": 0.1, "dist": 0.05 * (i + 1)}
        for i, c in enumerate(classes) for q in ("SIM_REDSHIFT_CMB", "peakmag_r")]})  # fmt: skip
    put("T2", {"by_class": [
        {"class": c, "auc": 0.9 + i / 50, "auc_without_top": 0.8 + i / 50, "auc_shape_only": 0.7,
         "top_feature": "duration", "n_per_side": 100}
        for i, c in enumerate(classes)]})  # fmt: skip
    put("T3", {
        "runs": [{"window": w, "level": "fine", "features": "lc", "model": m, "run": r, "seed": s,
                  "balanced_accuracy": 0.3 + 0.01 * s - (0.05 if w == "30d" else 0)}
                 for w in ("30d", "all") for m in models for r in ("transfer", "upper")
                 for s in seeds],
        "per_class": [{"window": "all", "level": "fine", "features": "lc", "model": m, "run": r,
                       "class": c, "precision": 0.5 + i / 10, "recall": 0.4, "f1": 0.45 + i / 10,
                       "n": 100 * (i + 1)}
                      for m in models for r in ("transfer", "upper")
                      for i, c in enumerate(classes)],
        # #148 part 2: confusion counts and ROC curves
        "confusion": [{"window": "all", "level": "fine", "features": "lc", "model": m,
                       "run": "transfer", "true": t, "pred": p, "n": 40 if t == p else 5}
                      for m in models for t in classes for p in classes],
        "roc": [{"window": "all", "level": "fine", "features": "lc", "model": m, "run": "transfer",
                 "class": c, "fpr": x, "tpr": min(1.0, x ** 0.3), "threshold": None if x in (0, 1)
                 else 1 - x, "auc": 0.8}
                for m in models for c in classes for x in (0, 0.1, 0.3, 0.6, 1)],
    })  # fmt: skip
    pd.DataFrame([{"window": "all", "level": "fine", "features": "lc", "model": m,
                   "run": "transfer", "DATASET": "views_ds" if k % 2 else "ELASTICC_TRAIN",
                   "MODEL": t, "SNID": f"{t}{k}", "true": t, "pred": p, "p_max": 0.5 + k / 100}
                  for m in models for t in classes for p in classes
                  for k in range(40 if t == p else 5)]).to_parquet(
        bdir / "T3" / "predictions.parquet")  # fmt: skip
    put("T5", {"binned": [
        {"target": "z", "features": "lc", "model": "rf", "run": r, "bin": "z", "lo": lo,
         "hi": lo + 0.5, "n": 100 - 20 * k, "bias": 0.02 * k * (1 if r == "transfer" else -1),
         "nmad": 0.05 + 0.02 * k, "outliers": 0.01 * k}
        for r in ("transfer", "elynx") for k, lo in enumerate((0.0, 0.5, 1.0, 1.5))]})  # fmt: skip
    put("T9", {
        "summary": [{"window": "all", "source": src, "level": lv, "features": "lc", "model": m,
                     "score": sc, "auc": a, "caught": a - 0.3, "n_unknown": 150}
                    for src, lv, m, sc, a in (
                        ("T3", "fine", "rf", "entropy", 0.9),
                        ("T3", "fine", "rf", "1 - max probability", 0.85),
                        ("isolation forest", "", "iforest", "isolation score", 0.93))],
        "per_class": [{"window": "all", "source": "T3", "level": "fine", "features": "lc",
                       "model": "rf", "score": "entropy", "class": c, "n": 50, "auc": a,
                       "caught": float("nan") if c == "Mdwarf-flare" else a - 0.3}
                      for c, a in (("AGN", 0.95), ("Mdwarf-flare", 0.7))],
        "confusion": [{"window": "all", "source": "T3", "level": "fine", "features": "lc",
                       "model": "rf", "true": "AGN", "pred": p, "n": n}
                      for p, n in (("TDE", 30), ("SLSN-I", 20))],
    })  # fmt: skip
    put("T10", {"folds": [
        {"window": "all", "setting": st, "unit": "family", "held_out": h, "group": g,
         "models": h, "model": "lgbm", "seed": sd, "n_held": 50, "recall_in": 0.6,
         "recall_out": 0.6 - d - 0.01 * sd, "drop": d + 0.01 * sd}
        for st in ("elynx", "cross") for h, g, d in (("SALT", "SNIa", 0.4), ("V19", "SNII", 0.1))
        for sd in (0, 1)]})  # fmt: skip
    put("T5nn", {"runs": [
        {"model": m, "features": "lc", "run": "transfer", "target": t, "seed": s, "cover68": 0.6,
         "cover95": 0.9, "bias": 0.01, "nmad": 0.1}
        for m in ("gru", "transformer") for t in ("z", "tpeak") for s in seeds]})  # fmt: skip
    put("T6", {"runs": [
        {"model": m, "run": r, "task": "points", "scored": "all", "objects": "all", "seed": 0,
         "cover68": 0.65, "truth_cover68": 0.6, "abs_err": 0.1}
        for m in ("gp", "np") for r in ("elynx", "transfer")]})  # fmt: skip
    put("T7", {"runs": [
        {"task": "forecast", "model": m, "run": "transfer", "cut": c, "horizon": h,
         "scored": "all", "objects": "all", "seed": 0, "abs_err": 0.1 + k, "cover68": 0.6}
        for m in ("gp", "gru") for k, (c, h) in enumerate(
            [("all", "0-3"), ("all", "3-7"), ("3", "all"), ("10", "all")])]})  # fmt: skip
    return bdir


@pytest.fixture(scope="session")
def bench_dir(tmp_path_factory):
    return write_bench(tmp_path_factory.mktemp("bench"))


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    return write_tiny(tmp_path_factory.mktemp("ds"))


@pytest.fixture(autouse=True)
def _no_real_state(tmp_path_factory, monkeypatch):
    """Keep tests out of the user's run records and settings."""
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path_factory.mktemp("elynx_state")))
    monkeypatch.setenv("ELYNX_SETTINGS_DIR", str(tmp_path_factory.mktemp("elynx_config")))
