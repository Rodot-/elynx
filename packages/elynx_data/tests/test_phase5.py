"""Phase 5: noiseless-curve and host targets, interpolation and forecasting, early-time cuts, augmentations."""

import json

import numpy as np
import pytest
import torch
from conftest import MODELS, T0, model_flux, write_dataset

from elynx_data import Catalog, ExportReader, Prepare, Split, export, leave_out, make_loader
from elynx_data.transforms import (
    AddNoise,
    FluxScale,
    Forecast,
    Interpolate,
    PointDropout,
    TimeCrop,
    TimeShift,
    Truncate,
)

QUIET = {"log": lambda *a: None}
POINTS = ["flux", "flux_err", "band"]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("p5")
    old = write_dataset(root, "OLD_DS", new_style=False, seed=1)
    new = write_dataset(root, "NEW_DS", new_style=True, seed=2, snid_start=500)
    cat = Catalog.open([old, new])
    split = Split.make(cat, "host", seed=0)
    out = {}
    for name, fmt, bands in (
        ("ex", "safetensors", "observed"),
        ("pq", "parquet", "observed"),
        ("all", "safetensors", "all"),
    ):
        prep = Prepare(
            points=POINTS,
            objects=["photoz"],
            targets=["class", "redshift", "noiseless", "host"],
            true_curve_step=2.0,
            true_curve_bands=bands,
        )
        export(cat, split, prep, root / name, file_format=fmt, shard_points=60_000, **QUIET)
        out[name] = root / name
    out["cat"] = cat
    return out


def test_noiseless_curve_matches_the_model(made):
    man = json.loads((made["ex"] / "manifest.json").read_text())
    times = np.array(man["true_curve"]["times"])
    assert times[0] == -30 and times[-1] == 100 and np.allclose(np.diff(times), 2.0)
    assert man["true_curve"]["files_missing"] == len(
        MODELS
    )  # NEW_DS chunk 0002 has no TRUEGRID file
    names = [f"{b['survey']}:{b['band']}" for b in man["bands"]]
    r = ExportReader(made["ex"], "train")
    without = checked = 0
    for i in range(0, len(r), 5):
        o = r[i]
        e, meta = o["entries"], o["meta"]
        if not len(e["band"]):
            without += 1
            continue
        assert set(e["band"].tolist()) <= set(o["points"]["band"].tolist())  # observed bands only
        assert "LSST:i" not in [names[b] for b in e["band"]]  # not in the band table
        k = list(MODELS).index(meta["model"])
        want = model_flux(meta["anchor_mjd"] + times, T0[(meta["dataset"], str(meta["snid"]))], k)
        for row in range(len(e["band"])):
            m = e["mask"][row]
            assert m.sum() > len(times) // 2
            assert np.allclose(e["flux"][row][m], want[m], rtol=0.02, atol=1.0)
            assert (e["flux"][row][~m] == 0).all()
        checked += 1
    assert without > 0 and checked > 20
    # every band of the band table that the file has
    ra = ExportReader(made["all"], "train")
    assert all(len(ra[i]["entries"]["band"]) in (0, 3) for i in range(0, len(ra), 9))


def test_parquet_entries_match(made):
    a, b = ExportReader(made["ex"], "val"), ExportReader(made["pq"], "val")
    for i in range(len(a)):
        for c in ("band", "flux", "mask"):
            assert np.array_equal(a[i]["entries"][c], b[i]["entries"][c])
    for x, y in zip(make_loader(made["ex"], "val"), make_loader(made["pq"], "val"), strict=True):
        assert all(torch.equal(x[k], y[k]) for k in x)


def test_host_target(made):
    cat = made["cat"].table.set_index(["DATASET", "SNID"])
    b = next(
        iter(make_loader(made["ex"], "train", batch_size=200, targets=["host"], shuffle=False))
    )
    keys = make_loader(made["ex"], "train").dataset.keys(b["index"])
    mass = np.array([cat.loc[(d, str(s)), "HOSTGAL_LOGMASS"] for d, s in keys])
    ok = mass > 0
    assert np.array_equal(b["host_mask"][:, 0].numpy(), ok) and (~ok).any()
    assert np.allclose(b["host"][ok, 0].numpy(), mass[ok]) and (b["host"][~ok, 0] == 0).all()
    with pytest.raises(ValueError, match="host targets"):
        Prepare(objects=["host_properties"], targets=["host"]).object_columns(specz_ok=True)


def test_noiseless_target_in_batches(made):
    b = next(iter(make_loader(made["ex"], "train", batch_size=64, targets=["noiseless"])))
    n_b = (b["true_band"] >= 0).sum(1)
    assert (
        b["true_flux"].shape[:2] == b["true_band"].shape
        and b["true_time"].shape[1] == b["true_flux"].shape[2]
    )
    assert not b["true_flux_mask"][b["true_band"] < 0].any()
    assert (n_b > 0).any()


def _objects(b, prefix=""):
    """Per object: sorted (time, flux) pairs from a padded batch."""
    out = []
    for r in range(len(b["index"])):
        m = b[prefix + "mask"][r]
        out.append(
            sorted(
                zip(
                    b[prefix + "time"][r][m].tolist(),
                    b[prefix + "flux"][r][m].tolist(),
                    strict=True,
                )
            )
        )
    return out


def test_interpolate_and_forecast(made):
    raw = next(iter(make_loader(made["ex"], "train", batch_size=64, seed=4)))
    full = _objects(raw)
    b = next(
        iter(
            make_loader(
                made["ex"], "train", batch_size=64, seed=4, transforms=[Interpolate(0.3, 3)]
            )
        )
    )
    ctx, qry = _objects(b), _objects(b, "query_")
    assert sum(len(q) for q in qry) > 0.2 * sum(len(f) for f in full)
    for f, c, q in zip(full, ctx, qry, strict=True):
        assert sorted(c + q) == f and len(c) >= min(3, len(f))
    b = next(
        iter(
            make_loader(
                made["ex"], "train", batch_size=64, seed=4, transforms=[Forecast((0, 20), 3)]
            )
        )
    )
    for f, c, q in zip(full, _objects(b), _objects(b, "query_"), strict=True):
        assert sorted(c + q) == f and len(c) >= min(3, len(f))
        if c and q:
            assert max(t for t, _ in c) < min(t for t, _ in q)
            assert max(t for t, _ in c) <= 20 or len(c) == 3
    with pytest.raises(ValueError, match="only one"):
        make_loader(made["ex"], "train", transforms=[Interpolate(), Forecast()])


def test_early_time_and_augmentations(made):
    kw = {"batch_size": 64, "seed": 2, "targets": ["class", "noiseless"]}
    raw = next(iter(make_loader(made["ex"], "train", **kw)))
    full = _objects(raw)
    b = next(
        iter(make_loader(made["ex"], "train", transforms=[Truncate((0, 10), min_keep=2)], **kw))
    )
    for f, c in zip(full, _objects(b), strict=True):
        assert set(c) <= set(f) and len(c) >= min(2, len(f))
        assert all(t <= 10 for t, _ in c) or len(c) == 2
    b = next(
        iter(make_loader(made["ex"], "train", transforms=[PointDropout(0.5, min_keep=4)], **kw))
    )
    assert all(
        set(c) <= set(f) and len(c) >= min(4, len(f))
        for f, c in zip(full, _objects(b), strict=True)
    )
    assert sum(map(len, _objects(b))) < 0.7 * sum(map(len, full))
    b = next(iter(make_loader(made["ex"], "train", transforms=[TimeCrop(15)], **kw)))
    assert all(len(c) >= 1 and c[-1][0] - c[0][0] <= 15 + 1e-3 for c in _objects(b))
    # time shift: one shift per object, applied to the noiseless curve's times too
    b = next(iter(make_loader(made["ex"], "train", transforms=[TimeShift(10)], **kw)))
    shift = b["true_time"][:, 0] - raw["true_time"][:, 0]
    assert shift.abs().max() <= 10 and shift.std() > 1
    m = raw["mask"]
    assert torch.allclose((b["time"] - raw["time"])[m], shift[:, None].expand_as(m)[m], atol=1e-4)
    # brightness: flux, errors and the noiseless curve scale together; the redshift target is
    # refused
    b = next(iter(make_loader(made["ex"], "train", transforms=[FluxScale(1.0)], **kw)))
    ratio = b["flux_err"][:, 0] / raw["flux_err"][:, 0]
    assert torch.allclose(
        b["true_flux"], raw["true_flux"] * ratio[:, None, None], rtol=1e-4, atol=1e-3
    )
    assert ratio.min() >= 10**-0.4 - 1e-6 and ratio.max() <= 10**0.4 + 1e-6
    with pytest.raises(ValueError, match="redshift"):
        make_loader(made["ex"], "train", transforms=[FluxScale(1.0)])
    make_loader(made["ex"], "train", transforms=[FluxScale(1.0)], allow_broken_targets=True)
    b = next(iter(make_loader(made["ex"], "train", transforms=[AddNoise(2.0)], **kw)))
    assert (b["flux_err"][m] >= raw["flux_err"][m] - 1e-4).all() and not torch.equal(
        b["flux"], raw["flux"]
    )


def test_transforms_are_repeatable(made):
    tf = [TimeShift(5), PointDropout(0.3), AddNoise(1.0), Forecast((0, 30))]
    a = make_loader(made["ex"], "train", batch_size=50, seed=9, transforms=tf)
    w = make_loader(made["ex"], "train", batch_size=50, seed=9, transforms=tf, num_workers=2)
    for x, y in zip(a, w, strict=True):
        assert all(torch.equal(x[k], y[k]) for k in x)
    a.set_epoch(5)
    e5 = next(iter(a))
    a.set_epoch(6)
    e6 = next(iter(a))
    assert e5["time"].shape != e6["time"].shape or not torch.equal(e5["time"], e6["time"])
    lo = leave_out(made["ex"], survey="ZTF", transforms=[PointDropout(0.5), Interpolate(0.2)])
    assert [type(t).__name__ for t in lo["test_unseen"].dataset.transforms] == ["Interpolate"]
    assert len(lo["train"].dataset.transforms) == 2


def test_packed_query(made):
    b = next(
        iter(
            make_loader(
                made["ex"], "train", batch_size=16, padded=False, transforms=[Interpolate(0.3)]
            )
        )
    )
    assert b["query_offsets"][-1] == len(b["query_flux"]) == int(b["query_length"].sum())
    assert (torch.bincount(b["query_batch"], minlength=16) == b["query_length"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_transforms_on_the_gpu(made):
    tf = [TimeShift(5), PointDropout(0.3), FluxScale(0.5), Interpolate(0.3)]
    kw = {"batch_size": 64, "seed": 3, "transforms": tf, "targets": ["noiseless", "host"]}
    for x, y in zip(
        make_loader(made["ex"], "train", **kw),
        make_loader(made["ex"], "train", in_memory="cuda", **kw),
        strict=True,
    ):
        for k in x:
            assert torch.allclose(x[k].float(), y[k].cpu().float(), atol=1e-4), k


class TinyInterpolator(torch.nn.Module):
    """For tests only: pools the visible points, then predicts each hidden point's flux from its time and band."""

    def __init__(self, n_bands, width=64):
        super().__init__()
        self.band = torch.nn.Embedding(n_bands, 8)
        self.enc = torch.nn.Sequential(
            torch.nn.Linear(10, width), torch.nn.GELU(), torch.nn.Linear(width, width)
        )
        self.dec = torch.nn.Sequential(
            torch.nn.Linear(width + 9, width), torch.nn.GELU(), torch.nn.Linear(width, 1)
        )

    def forward(self, b):
        x = torch.cat(
            [b["time"][..., None] / 100, b["flux"][..., None] / 500, self.band(b["band"])], -1
        )
        h = self.enc(x) * b["mask"][..., None]
        ctx = h.sum(1) / b["mask"].sum(1, keepdim=True).clamp(min=1)
        q = torch.cat([b["query_time"][..., None] / 100, self.band(b["query_band"])], -1)
        c = ctx[:, None, :].expand(-1, q.shape[1], -1)
        return self.dec(torch.cat([c, q], -1))[..., 0] * 500


def test_tiny_interpolator_learns(made):
    """Filling in hidden points through the loader: better than each object's mean visible flux."""
    torch.manual_seed(0)
    tf = [Interpolate(0.3, min_context=5)]
    train = make_loader(made["ex"], "train", batch_size=64, transforms=tf)
    test = make_loader(made["ex"], "test", batch_size=256, transforms=tf)
    model = TinyInterpolator(len(train.dataset.band_names))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(15):
        for b in train:
            m = b["query_mask"]
            loss = ((model(b) - b["query_flux"])[m] ** 2 / b["query_flux_err"][m] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    err_model = err_mean = 0.0
    with torch.no_grad():
        for b in test:
            m = b["query_mask"]
            mean = (b["flux"] * b["mask"]).sum(1) / b["mask"].sum(1).clamp(min=1)
            err_model += float(((model(b) - b["query_flux"])[m] ** 2).sum())
            err_mean += float(((mean[:, None] - b["query_flux"]).expand_as(m)[m] ** 2).sum())
    assert err_model < 0.5 * err_mean, (err_model, err_mean)


def test_standardize_with_hidden_points(made):
    """Visible and hidden points are scaled the same way, after the transforms."""
    kw = {"batch_size": 32, "seed": 1, "transforms": [Interpolate(0.3)]}
    raw = next(iter(make_loader(made["ex"], "train", **kw)))
    b = next(iter(make_loader(made["ex"], "train", standardize=["flux"], **kw)))
    sc = ExportReader(made["ex"], "train").manifest["scaling"]["points"]["flux"]
    for p in ("", "query_"):
        m = raw[p + "mask"]
        assert torch.allclose(
            b[p + "flux"][m], (raw[p + "flux"][m] - sc["mean"]) / sc["std"], atol=1e-5
        )
