"""SELDON compatibility: the data module's batches and the Parquet converter.

SELDON itself is not needed: the expected batch layout, and a short numpy copy of what SELDON's
``LightCurvePreprocessor.get`` + ``enhanced_collate_fn`` do with their default settings
(``FullSample``, no resampling), are written out here from skai-institute/seldon 4d4b907. The same
comparison against SELDON's own code was run by hand when the module was written (see
.claude/SELDON_PLAN.md).
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from elynx_data.seldon import SeldonDataModule, _time_spans
from elynx_data.transforms import Interpolate

B, P, L = 8, 20, 60


def _dm(ex, **kw):
    args = dict(batch_size=B, max_points=P, max_length=L, min_points=3, surveys=["LSST"])
    args.update(kw)
    dm = SeldonDataModule(ex, **args)
    dm.setup()
    return dm


def _layout(meta: bool) -> dict:
    """{key: (shape, dtype)} of a SELDON batch (enhanced_collate_fn)."""
    c = 4 if meta else 3
    out = {
        "x_input": ((B, P, c), torch.float32),
        "x_input_full": ((B, L, c), torch.float32),
        "band_idx": ((B, P, 1), torch.int64),
        "time_full": ((B, L, 1), torch.float32),
        "flux_full": ((B, L, 1), torch.float32),
        "flux_err_full": ((B, L, 1), torch.float32),
        "band_idx_full": ((B, L, 1), torch.int64),
        "in_sample_mask": ((B, L), torch.bool),
        "pad_mask_part": ((B, P), torch.bool),
        "pad_mask_full": ((B, L), torch.bool),
        "lengths": ((B,), torch.int64),
        "class_weight": ((B,), torch.float32),
        "band_weight": ((B, L), torch.float64),
    }
    if meta:
        out["detection_flag"] = ((B, L), torch.float32)
        out["redshift"] = ((B,), torch.float32)
        out["redshift_error"] = ((B,), torch.float32)  # SELDON 575c4d6
    return out


@pytest.mark.parametrize("meta", [False, True])
def test_batch_layout_matches_seldon(ex, meta):
    dm = _dm(ex, include_meta_data=meta)
    b = next(iter(dm.train_dataloader()))
    lists = ["flux_norm_info", "time_norm_info", "raw_idx", "class_name"]
    assert set(b) == set(_layout(meta)) | set(lists) | {"time_sorted", "sequence_batch_mask"}
    for k, (shape, dtype) in _layout(meta).items():
        assert tuple(b[k].shape) == shape and b[k].dtype == dtype, k
    assert b["time_sorted"] is None and b["sequence_batch_mask"] is None
    for k in lists:
        assert isinstance(b[k], list) and len(b[k]) == B
    assert b["flux_norm_info"][0][:3] == ["log", "log", "minmax"]
    assert all(n in dm.class_map for n in b["class_name"])
    # what SELDON's training code reads from the data module
    for a in (
        "class_map",
        "batch_size",
        "band_index_map",
        "index_band_map",
        "band_index_to_colors",
    ):
        assert getattr(dm, a) is not None
    x = torch.linspace(-50, 5000, 7, dtype=torch.float64)
    assert torch.allclose(dm.dataset.inverse_transform(dm.dataset.transform(x)), x)
    assert dm.dataset.flux_normalizer.max_value > 0


def _seldon_reference(lc, bands, det, dm, meta):
    """What SELDON does to one light curve with FullSample, no resampling, window start 0."""
    lc = lc[:L]
    bands, det = bands[:L], (det[:L] if meta else None)
    f, e = lc[:, 1].astype(np.float64), lc[:, 2].astype(np.float64)
    f, e = dm.dataset.transform(f, e)
    lc = np.c_[lc[:, 0], f, e].astype(np.float32)
    if meta:
        lc = np.hstack([lc, det[:, None].astype(np.float32)])
    aug = np.arange(len(lc))[:P]
    t0 = lc[aug, 0].min()
    lc[:, 0] = (lc[:, 0] - t0) / dm.flux_stats["t_max"] + dm.t_offset
    pad = L - len(lc)
    full = np.pad(lc, ((0, pad), (0, 0)), mode="edge")
    part = lc[aug]
    x_in = np.pad(part, ((0, P - len(part)), (0, 0)), mode="edge")
    in_sample = np.zeros(L, bool)
    in_sample[aug] = True
    return {
        "x_input": x_in,
        "x_input_full": full,
        "band_idx_full": np.pad(bands, (0, pad)),
        "band_idx": np.pad(bands[aug], (0, P - len(aug))),
        "in_sample_mask": in_sample,
        "pad_mask_full": np.arange(L) < len(lc),
        "pad_mask_part": np.arange(P) < len(aug),
        "band_weight": np.pad(np.array([dm.band_weights[k] for k in bands]), (0, pad)),
        "lengths": len(lc),
    }


@pytest.mark.parametrize("meta", [False, True])
def test_values_match_seldon_reference(ex, meta):
    dm = _dm(ex, include_meta_data=meta, t_max=40.0, t_offset=-1.0)
    raw = next(iter(dm._loaders["val"]))
    out = dm.to_seldon(raw, False, np.random.default_rng(0))
    for i in range(len(raw["class"])):
        m = raw["mask"][i]
        o = np.argsort(raw["time"][i][m].numpy(), kind="stable")
        lc = np.c_[raw["time"][i][m], raw["flux"][i][m], raw["flux_err"][i][m]][o]
        bands = dm._band_lookup[raw["band"][i][m].long()].numpy()[o]
        det = raw["detected"][i][m].numpy()[o] if meta else None
        ref = _seldon_reference(lc.astype(np.float32), bands, det, dm, meta)
        for k, v in ref.items():
            got = out[k][i].squeeze(-1) if k in ("band_idx_full", "band_idx") else out[k][i]
            got = np.asarray(got, dtype=np.float64)
            np.testing.assert_allclose(got, np.asarray(v, np.float64), 1e-5, 1e-6, err_msg=k)


def test_hidden_points_are_in_the_full_curve_only(ex):
    dm = _dm(ex, transforms=[Interpolate(0.4, min_context=3)], max_points=200, max_length=400)
    b = next(iter(dm.train_dataloader()))
    part, valid = b["in_sample_mask"], b["pad_mask_full"]
    assert (part & ~valid).sum() == 0
    assert 0.2 < 1 - part.sum().item() / valid.sum().item() < 0.6  # about 40% hidden
    for i in range(B):
        pos = torch.nonzero(part[i]).squeeze(1)
        n = int(b["pad_mask_part"][i].sum())
        assert n == len(pos)
        assert torch.equal(b["x_input"][i, :n], b["x_input_full"][i, pos])
        assert b["x_input"][i, 0, 0] == 0.0  # time 0 at the first visible point


def test_long_curves_are_windowed(ex):
    dm = _dm(ex, max_length=10, max_points=5)
    b = next(iter(dm.train_dataloader()))
    assert (b["lengths"] <= 10).all() and b["pad_mask_part"].sum(1).max() <= 5


def test_band_maps(ex):
    dm = _dm(ex, band_names="survey", surveys=None)
    assert dm.band_index_map == {"LSST_g": 0, "LSST_r": 1, "ZTF_r": 2}
    plain = _dm(ex, surveys=None)  # LSST r and ZTF r share SELDON's "r"
    assert plain.band_index_map["r"] == 1
    with pytest.raises(ValueError, match="not in the band map"):
        _dm(ex, band_index_map={"g": 0})


def test_t_max_infer_and_spans(ex):
    dm = _dm(ex, t_max="infer", surveys=None)
    st = dm._loaders["train"].dataset.store
    spans = []
    for i in range(st.n_objects):
        t = np.asarray(st._points[st.shard_of[i]]["time"][st.lo[i] : st.hi[i]])
        spans.append(t.max() - t.min() if len(t) else 0.0)
    np.testing.assert_allclose(_time_spans(st), spans)
    assert dm.t_max == pytest.approx(float(np.std(spans)))


def test_redshift_choices(ex):
    dm = _dm(ex, include_meta_data=True)
    b = next(iter(dm.val_dataloader()))
    assert torch.isfinite(b["redshift"]).all()
    with pytest.raises(ValueError):
        SeldonDataModule(ex, redshift="spec")


# ---------------------------------------------------------------------------- converter
def _converter():
    path = Path(__file__).resolve().parents[3] / "scripts" / "to_seldon_parquet.py"
    spec = importlib.util.spec_from_file_location("to_seldon_parquet", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_converter_lsst(datasets, tmp_path):
    conv = _converter()
    out = tmp_path / "s.parquet"
    assert conv.main([str(datasets[1]), "-o", str(out)]) == 0
    d = pd.read_parquet(out)
    for c in ("SNID", "ELASTICC_class", "REDSHIFT_FINAL", "REDSHIFT_FINAL_ERR", "MJD", "FLUXCAL",
              "FLUXCALERR", "BAND", "PHOTFLAG", "class"):  # fmt: skip
        assert c in d.columns, c
    assert d["SNID"].is_unique
    for _, r in d.head(20).iterrows():
        n = len(r["MJD"])
        assert (
            len(r["FLUXCAL"]) == len(r["FLUXCALERR"]) == len(r["BAND"]) == len(r["PHOTFLAG"]) == n
        )
        assert (np.diff(r["MJD"]) >= 0).all()
        assert set(r["BAND"]) <= {"g", "r"} and set(r["SURVEY"]) == {"LSST"}
    assert set(d["class"]) >= {"SNIa", "SNII"}


def test_converter_band_choices(datasets, tmp_path):
    conv = _converter()
    with pytest.raises(SystemExit, match="share band numbers"):
        conv.main([str(datasets[1]), "-o", str(tmp_path / "a.parquet"), "--surveys", "LSST,ZTF"])
    out = tmp_path / "b.parquet"
    conv.main([str(datasets[1]), "-o", str(out), "--surveys", "all", "--band-names", "survey",
               "--models", "TDE"])  # fmt: skip
    bmap = json.loads(Path(str(out) + ".bands.json").read_text())
    assert bmap["strings"] == ["LSST_g", "LSST_r", "ZTF_r"]
    assert bmap["band_index_map"] == {"LSST_g": 0, "LSST_r": 1, "ZTF_r": 2,
                                      "lsst_g": 0, "lsst_r": 1, "ztf_r": 2}  # fmt: skip
    d = pd.read_parquet(out)
    assert set(d["ELASTICC_class"]) == {"TDE"}
    assert set(np.concatenate(d["BAND"].to_numpy())) == set(bmap["strings"])
    with pytest.raises(SystemExit, match="exists"):
        conv.main([str(datasets[1]), "-o", str(out)])


# ---------------------------------------------------------------------------- config generator
def _script(name: str):
    path = Path(__file__).resolve().parents[3] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The parts of SELDON's TAE/configs/ModularSELDON.yaml that the generator changes.
_BASE = {
    "band_names": ["lsstg"],
    "dataset": {
        "name": "FlexibleLightCurveDataLoader",
        "config": {
            "lightcurve_path": ["/somewhere/complete.parquet"],
            "fine_tune_data": None,
            "class_mapping": {"SNIIP": "SNII", "snia": "SNIa"},
            "class_filter": ["SNIa", "SNII"],
            "min_points": 8, "max_points": 256, "max_length": 384,
            "batch_size": 512, "num_workers": 16, "num_views": 4,
            "band_index_map": {"name": "BandIndexMap", "config": {"mode": "sncosmo"}},
        },
    },
    "model_params": {"config": {"num_classes": 17, "embedder": {"config": {"band_embedding": {
        "config": {"bandpass": {"name": "BandIndexMap", "config": {"mode": "sncosmo"}}}}}}}},
    "exp_params": {"config": {
        "reconstruction_weight": 0.0, "elbo_weight": 0.0, "energy_weight": 0.0,
        "lejepa_weight": 1.0, "i2sb_weight": 0.0, "redshift_weight": 0.0,
        "params": {"optimizer": {"config": {
            "optimizer_kwargs": {"lr": 1e-3}, "num_warmup_steps": 20000,
            "scheduler": {"config": {"T_max": 200000}}}}},
    }},
    "trainer_params": {"max_epochs": -1, "max_steps": 220000, "log_every_n_steps": 25},
    "logging_params": {"save_dir": "/somewhere/logs", "name": "x"},
}  # fmt: skip


def _seldon_file(datasets, tmp_path):
    out = tmp_path / "s.parquet"
    _converter().main(
        [str(datasets[1]), "-o", str(out), "--surveys", "all", "--band-names", "survey"]
    )
    return out


@pytest.mark.parametrize("preset", ["jepa", "autoencoder"])
def test_make_seldon_config(datasets, tmp_path, preset):
    import yaml

    gen = _script("make_seldon_config")
    data = _seldon_file(datasets, tmp_path)
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(_BASE))
    out = tmp_path / "run"
    assert gen.main(["--base", str(base), "--data", str(data), "--preset", preset,
                     "--out", str(out), "--max-steps", "100"]) == 0  # fmt: skip
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    ds = cfg["dataset"]["config"]
    assert ds["lightcurve_path"] == [str(data.resolve())]
    models = set(pd.read_parquet(data, columns=["ELASTICC_class"])["ELASTICC_class"])
    for m in models:
        assert ds["class_mapping"][m] == gen.ELYNX_TO_SELDON.get(m, m)
    assert ds["class_mapping"]["SNIIP"] == "SNII"  # SELDON's own entries are kept
    assert ds["class_filter"] == sorted({gen.ELYNX_TO_SELDON.get(m, m) for m in models})
    assert cfg["model_params"]["config"]["num_classes"] == len(ds["class_filter"])
    want = gen.PRESETS[preset]
    assert ds["num_views"] == want["num_views"] and ds["batch_size"] == want["batch_size"]
    for k, v in want["weights"].items():
        assert cfg["exp_params"]["config"][k] == v
    opt = cfg["exp_params"]["config"]["params"]["optimizer"]["config"]
    assert opt["scheduler"]["config"]["T_max"] == 100 and opt["num_warmup_steps"] == 10
    assert cfg["trainer_params"]["max_steps"] == 100
    # one filter curve file per survey and band, lower-case names, used by loader and model
    bmap = ds["band_index_map"]
    assert bmap["config"]["mode"] == "files"
    emb = cfg["model_params"]["config"]["embedder"]["config"]["band_embedding"]["config"]
    assert emb["bandpass"] == bmap
    files = bmap["config"]["filedict"]
    assert sorted(files) == ["lsst_g", "lsst_r", "ztf_r"]
    for f in files.values():
        curve = np.loadtxt(f)
        assert curve.shape[1] == 2 and 2900 < curve[:, 0].min() < curve[:, 0].max() < 12100
        assert curve[:, 1].max() > 0


def test_make_seldon_config_needs_band_map(datasets, tmp_path):
    import yaml

    gen = _script("make_seldon_config")
    plain = tmp_path / "plain.parquet"
    _converter().main([str(datasets[1]), "-o", str(plain)])
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(_BASE))
    with pytest.raises(SystemExit, match="band-names survey"):
        gen.main(["--base", str(base), "--data", str(plain), "--preset", "jepa",
                  "--out", str(tmp_path / "r")])  # fmt: skip


def test_seldon_own_loader_reads_our_config(datasets, tmp_path):
    """SELDON's FlexibleLightCurveDataLoader, set up from the generated config (needs SELDON)."""
    loader_mod = pytest.importorskip("TAE.datasets.lightcurve_dataloader2")
    import TAE
    import yaml
    from TAE.datasets.bandpasses import BandIndexMap

    gen = _script("make_seldon_config")
    data = _seldon_file(datasets, tmp_path)
    # the test datasets have no redshifts; SELDON drops objects with a missing value
    d = pd.read_parquet(data)
    d["REDSHIFT_FINAL"], d["REDSHIFT_FINAL_ERR"] = 0.1, 0.01
    d.to_parquet(data)
    base = Path(TAE.__file__).parent / "configs" / "ModularSELDON.yaml"
    out = tmp_path / "run"
    gen.main(["--base", str(base), "--data", str(data), "--preset", "jepa", "--out", str(out),
              "--min-points", "3", "--num-workers", "0", "--batch-size", "4"])  # fmt: skip
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    ds = dict(cfg["dataset"]["config"])
    ds["band_index_map"] = BandIndexMap(**ds["band_index_map"]["config"])
    ds["pin_memory"] = False
    dm = loader_mod.FlexibleLightCurveDataLoader(**ds)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert len(dm.full_light_curves) > 0
    assert set(dm.full_light_curves["class"]) <= set(cfg["dataset"]["config"]["class_filter"])
    assert batch is not None


def test_views_match_seldon_layout(ex):
    """num_views > 1: SELDON 575c4d6's enhanced_collate_fn_n_views keys (_g0, _v0, ...)."""
    n_views = 3
    dm = _dm(ex, include_meta_data=True, num_views=n_views)
    b = next(iter(dm.train_dataloader()))
    lists = ["flux_norm_info", "time_norm_info", "raw_idx", "class_name"]
    base = set(_layout(True)) | set(lists) | {"time_sorted", "sequence_batch_mask"}
    suffixes = ["_g0"] + [f"_v{i}" for i in range(n_views)]
    assert set(b) == base | {k + s for k in base for s in suffixes}
    for s in [""] + suffixes:
        for k, (shape, dtype) in _layout(True).items():
            assert tuple(b[k + s].shape) == shape and b[k + s].dtype == dtype, k + s
    for s in suffixes:
        # every view starts at the main view's time zero: its first point has time t_offset
        first = b["x_input" + s][:, 0, 0]
        assert torch.allclose(first, torch.full_like(first, dm.t_offset), atol=1e-6), s
        # labels and redshifts are the main view's
        assert b["class_name" + s] == b["class_name"]
        assert torch.equal(b["redshift" + s], b["redshift"])
        # a view only shows points of its own full curve
        assert (b["in_sample_mask" + s] <= b["pad_mask_full" + s]).all()
    # the global view shows every point from t0 on (up to max_points); local views show fewer
    n_g = b["pad_mask_part_g0"].sum(1)
    assert (n_g == b["pad_mask_full_g0"].sum(1).clamp(max=P)).all()
    n_v = torch.stack([b[f"pad_mask_part_v{i}"].sum(1) for i in range(n_views)])
    assert (n_v <= n_g).all() and (n_v < n_g).any()
    with pytest.raises(ValueError):
        SeldonDataModule(ex, num_views=0)


@pytest.mark.parametrize("views", [1, 4])
def test_module_batches_match_seldon_own_loader(datasets, tmp_path, ex, views):
    """Same keys, dtypes and shapes as a batch of SELDON's own loader (needs SELDON)."""
    loader_mod = pytest.importorskip("TAE.datasets.lightcurve_dataloader2")
    import TAE
    import yaml
    from TAE.datasets.bandpasses import BandIndexMap

    gen = _script("make_seldon_config")
    data = _seldon_file(datasets, tmp_path)
    d = pd.read_parquet(data)
    d["REDSHIFT_FINAL"], d["REDSHIFT_FINAL_ERR"] = 0.1, 0.01
    d.to_parquet(data)
    base = Path(TAE.__file__).parent / "configs" / "ModularSELDON.yaml"
    out = tmp_path / "run"
    gen.main(["--base", str(base), "--data", str(data), "--preset", "jepa", "--out", str(out),
              "--min-points", "3", "--num-workers", "0", "--batch-size", str(B),
              "--num-views", str(views)])  # fmt: skip
    ds = dict(yaml.safe_load((out / "config.yaml").read_text())["dataset"]["config"])
    ds["band_index_map"] = BandIndexMap(**ds["band_index_map"]["config"])
    ds["pin_memory"] = False
    theirs = loader_mod.FlexibleLightCurveDataLoader(**ds)
    theirs.setup()
    ref = next(iter(theirs.train_dataloader()))
    dm = _dm(ex, include_meta_data=True, num_views=views, max_points=ds["max_points"],
             max_length=ds["max_length"])  # fmt: skip
    ours = next(iter(dm.train_dataloader()))
    assert set(ours) == set(ref)
    for k, v in ref.items():
        if isinstance(v, torch.Tensor):
            assert tuple(ours[k].shape) == tuple(v.shape) and ours[k].dtype == v.dtype, k
        else:
            assert type(ours[k]) is type(v), k
