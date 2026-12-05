"""PyTorch loaders, balancing, targets, survey encodings, leave-one-survey-out, and a tiny test-only model."""

import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import write_dataset
from elynx_data import Balance, Catalog, ExportReader, Prepare, Split, class_weights, export, leave_out, make_loader
from elynx_data.encodings import band_table, curve_columns, curve_grid, rest_frame_curves
from elynx_data.targets import Target

QUIET = {"log": lambda *a: None}


@pytest.fixture(scope="module")
def ex(tmp_path_factory):
    """An export with several shards per split, band features, an object feature (photo-z), class and redshift."""
    root = tmp_path_factory.mktemp("p3")
    old = write_dataset(root, "OLD_DS", new_style=False, seed=1)
    new = write_dataset(root, "NEW_DS", new_style=True, seed=2, snid_start=500)
    cat = Catalog.open([old, new])
    split = Split.make(cat, "random", seed=0)
    prep = Prepare(points=["flux", "flux_err", "band", "detected", "exptime"], objects=["photoz"],
                   targets=["class", "redshift"], band_features=["curve", "curve_summary", "depth", "space"],
                   curve_grid=(1000, 300000, 32))
    export(cat, split, prep, root / "ex", shard_points=60_000, **QUIET)
    return root / "ex"


def _keyset(loader):
    return [b["index"].tolist() for b in loader]


def test_batches_match_the_files(ex):
    r = ExportReader(ex, "train")
    assert len(r.shards) > 1
    for kw in ({}, {"in_memory": True}):
        loader = make_loader(ex, "train", batch_size=50, shuffle=False, **kw)
        ds = loader.dataset
        seen = 0
        for b in loader:
            for row, i in enumerate(b["index"].tolist()):
                o = r[int(ds.objects[i])]
                n = int(b["length"][row])
                assert n == len(o["points"]["time"]) and b["mask"][row].sum() == n and not b["mask"][row, n:].any()
                for c in ("time", "flux", "flux_err"):
                    assert np.array_equal(b[c][row, :n].numpy(), o["points"][c])
                assert np.array_equal(b["band"][row, :n].numpy(), o["points"]["band"])
                assert (b["flux"][row, n:] == 0).all()
                assert int(b["class"][row]) == int(o["targets"]["class"])
                assert np.isclose(float(b["redshift"][row]), o["targets"]["redshift"])
                assert np.array_equal(b["features"][row].numpy(), o["features"])
                seen += 1
        assert seen == len(r)
    # band -> survey, and packed batches hold the same points
    b = next(iter(make_loader(ex, "train", batch_size=7, shuffle=False, padded=False)))
    assert b["offsets"].tolist()[-1] == len(b["flux"]) == int(b["length"].sum())
    assert (b["batch"].bincount() == b["length"]).all()
    surveys = make_loader(ex, "train").dataset.surveys
    names = make_loader(ex, "train").dataset.band_names
    assert [surveys[int(s)] for s in b["survey"][:3]] == [names[int(k)].split(":")[0] for k in b["band"][:3]]
    one = make_loader(ex, "train").dataset[0]
    assert one["flux"].ndim == 1 and one["class"].ndim == 0


def test_same_seed_same_batches_with_workers(ex):
    a = make_loader(ex, "train", batch_size=40, seed=3)
    b = make_loader(ex, "train", batch_size=40, seed=3, num_workers=2)
    ka, kb = _keyset(a), _keyset(b)
    assert ka == kb
    assert _keyset(a) != ka  # the next iteration is the next epoch
    a.set_epoch(0)
    assert _keyset(a) == ka
    first = next(iter(b))
    a.set_epoch(1)
    b.set_epoch(1)
    assert torch.equal(next(iter(a))["flux"], next(iter(b))["flux"])
    assert first["flux"].shape[0] == 40


def test_workers_started_with_spawn(ex):
    """With 'spawn' (or 'forkserver', the default from Python 3.14) the memory maps are reopened, not copied."""
    a = make_loader(ex, "val", batch_size=40)
    b = make_loader(ex, "val", batch_size=40, num_workers=1, multiprocessing_context="spawn")
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x["flux"], y["flux"])


def test_ranks_share_the_work(ex):
    n = len(make_loader(ex, "train").dataset)
    parts = [_keyset(make_loader(ex, "train", batch_size=32, rank=r, world_size=3, drop_last=True)) for r in range(3)]
    assert len({len(p) for p in parts}) == 1
    flat = [i for p in parts for b in p for i in b]
    assert len(flat) == len(set(flat)) and len(flat) > n - 3 * 32 * 2
    full = [_keyset(make_loader(ex, "train", batch_size=32, rank=r, world_size=3)) for r in range(3)]
    assert {i for p in full for b in p for i in b} == set(range(n))
    assert len({len(p) for p in full}) == 1


def test_resume_part_way(ex):
    a = make_loader(ex, "train", batch_size=30, seed=5)
    it = iter(a)
    for _ in range(4):
        next(it)
    state = a.state_dict()
    rest = [b["index"].tolist() for b in it]
    assert state == {"epoch": 0, "batches_done": 4, "seed": 5}
    b = make_loader(ex, "train", batch_size=30, seed=5)
    b.load_state_dict(state)
    assert _keyset(b) == rest
    assert b.epoch == 1


def test_max_points_and_buckets(ex):
    loader = make_loader(ex, "train", batch_size=None, max_points=4000, bucket=True)
    lens = loader.dataset.lengths
    sizes = []
    for b in loader:
        assert b["mask"].numel() <= 4000 or len(b["length"]) == 1
        sizes.append(b["mask"].numel())
    assert sum(len(x) for x in loader.sampler.batches(1)) == len(lens)
    plain = make_loader(ex, "train", batch_size=None, max_points=4000)
    pad = lambda ld: sum(int(b["mask"].numel() - b["mask"].sum()) for b in ld)  # noqa: E731
    assert pad(loader) <= pad(plain)


def test_balancing(ex):
    store = make_loader(ex, "train").dataset.store
    lab = store.objects["target.class"]
    natural = np.bincount(lab)
    assert natural.max() > 5 * natural[natural > 0].min()

    loader = make_loader(ex, "train", balance=Balance(per_class=100), batch_size=64)
    got = np.bincount(np.concatenate([b["class"].numpy() for b in loader]), minlength=len(natural))
    assert all(abs(got[c] - 100) <= 1 for c in np.flatnonzero(natural))

    bal = Balance(by=["class"], max_repeat=2)
    exp = bal.expected_counts(store)
    assert exp.max() <= 2 + 1e-9 and np.isclose(exp.sum(), len(lab))
    rep = bal.report(store)
    assert rep["before"].sum() == len(lab) and np.isclose(rep["after"].sum(), len(lab), atol=1)
    loader = make_loader(ex, "train", balance=bal, batch_size=64)
    idx = np.concatenate([b["index"].numpy() for b in loader])
    assert np.bincount(idx).max() <= 2

    # tempered: between natural and equal
    half = Balance(by=["class"], power=0.5).report(store)["after"]
    full = Balance(by=["class"]).report(store)["after"]
    assert half.max() > full.max() and np.ptp(full) < 1

    # several keys at once, and loss weights
    rep = Balance(by=["class", "survey", "redshift", "length"], z_bins=3, length_bins=3).report(store)
    assert set(rep.index.names) == {"class", "survey", "redshift", "length"}
    w = class_weights(store)
    assert np.isclose((w[lab]).mean(), 1.0) and w[np.argmax(natural)] == w[natural > 0].min()


def test_survey_dropout(ex):
    loader = make_loader(ex, "train", batch_size=64, survey_dropout=0.5, seed=1)
    full = make_loader(ex, "train", batch_size=64, seed=1)
    fewer = 0
    for a, b in zip(loader, full, strict=True):
        assert torch.equal(a["index"], b["index"])
        assert (a["length"] > 0).all() and (a["length"] <= b["length"]).all()
        fewer += int((a["length"] < b["length"]).sum())
        for row in range(len(a["index"])):
            assert set(a["survey"][row][a["mask"][row]].tolist()) <= set(b["survey"][row][b["mask"][row]].tolist())
    assert fewer > 0
    loader.set_epoch(0)
    again = make_loader(ex, "train", batch_size=64, survey_dropout=0.5, seed=1)
    assert torch.equal(next(iter(loader))["flux"], next(iter(again))["flux"])
    band = make_loader(ex, "train", batch_size=64, band_dropout=0.9, seed=1)
    assert all((b["length"] > 0).all() for b in band)


def test_leave_one_survey_out(ex):
    loaders = leave_out(ex, survey="ZTF", batch_size=64)
    names = loaders["train"].dataset.band_names
    ztf = [k for k, n in enumerate(names) if n.startswith("ZTF:")]
    for b in loaders["train"]:
        assert not np.isin(b["band"][b["mask"]].numpy(), ztf).any()
    for b in loaders["test_unseen"]:
        assert np.isin(b["band"][b["mask"]].numpy(), ztf).all()
    seen = {i for b in loaders["test_seen"] for i in b["index"].tolist()}
    assert len(seen) == len(loaders["test_seen"].dataset)
    vals, present, _ = band_table(loaders["test_unseen"])
    assert present[ztf].all()  # the left-out survey's bands are still described
    one_band = leave_out(ex, band="LSST:g", batch_size=64)
    g = names.index("LSST:g")
    assert all((b["band"][b["mask"]] != g).all() for b in one_band["train"])
    with pytest.raises(ValueError, match="unknown survey"):
        make_loader(ex, "train", drop_surveys=["XYZ"])


def test_band_table_and_rest_frame(ex):
    loader = make_loader(ex, "train")
    vals, present, names = band_table(loader)
    cc = curve_columns(names)
    assert vals.shape == (3, len(names)) and len(cc) == 32
    k = names.index("depth_5sigma_mag")
    assert abs(float(vals[:, k].mean())) < 1e-5  # standardized over the bands
    raw, _, _ = band_table(loader, standardize=False)
    assert torch.equal(raw[:, cc], vals[:, cc])
    grid = curve_grid(loader)
    curves = vals[:, cc]
    z = torch.tensor([0.0, np.exp(np.log(grid[1] / grid[0]) * 3) - 1])  # z that shifts by exactly 3 grid cells
    rf = rest_frame_curves(curves, grid, z)
    assert rf.shape == (2, 3, 32)
    assert torch.allclose(rf[0], curves)
    assert torch.allclose(rf[1][:, :-3], curves[:, 3:], atol=1e-5) and (rf[1][:, -3:] == 0).all()
    # a peak moves to shorter wavelength in the rest frame
    assert (rf[1].argmax(-1) <= curves.argmax(-1)).all()


def test_targets_custom_and_transform(ex):
    class Faint(Target):
        name = "faint"

        def __call__(self, objects, store):
            return {"faint": store.objects["target.redshift"][objects] > 0.5}

    from elynx_data.targets import RedshiftTarget

    b = next(iter(make_loader(ex, "val", targets=["class", RedshiftTarget("log1p"), Faint()], batch_size=16)))
    r = next(iter(make_loader(ex, "val", batch_size=16)))
    assert torch.allclose(b["redshift"], torch.log1p(r["redshift"]))
    assert torch.equal(b["faint"], r["redshift"] > 0.5)
    only = next(iter(make_loader(ex, "val", targets=[], batch_size=16)))
    assert "class" not in only and "redshift" not in only
    with pytest.raises(ValueError, match="unknown target"):
        make_loader(ex, "val", targets=["colour"])


def test_standardize(ex):
    b = next(iter(make_loader(ex, "train", standardize=["flux"], shuffle=False)))
    raw = next(iter(make_loader(ex, "train", shuffle=False)))
    sc = ExportReader(ex, "train").manifest["scaling"]["points"]["flux"]
    m = raw["mask"]
    assert torch.allclose(b["flux"][m], (raw["flux"][m] - sc["mean"]) / sc["std"], atol=1e-5)


def test_torch_not_imported_until_needed():
    code = "import sys, elynx_data; assert 'torch' not in sys.modules; elynx_data.make_loader; assert 'torch' in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_batches_built_on_the_gpu(ex):
    cpu = make_loader(ex, "train", batch_size=64, seed=2, survey_dropout=0.3)
    gpu = make_loader(ex, "train", batch_size=64, seed=2, survey_dropout=0.3, in_memory="cuda")
    for a, b in zip(cpu, gpu, strict=True):
        assert b["flux"].is_cuda
        for k in a:
            assert torch.equal(a[k], b[k].cpu()), k


# ---------------------------------------------------------------------- test-only model
class TinyModel(torch.nn.Module):
    """For tests only (not part of the package): each point -> small MLP, then mean and max over points."""

    def __init__(self, n_band_features, n_obj, n_classes, width=48):
        super().__init__()
        self.point = torch.nn.Sequential(torch.nn.Linear(3 + n_band_features, width), torch.nn.GELU(),
                                         torch.nn.Linear(width, width), torch.nn.GELU())
        self.head = torch.nn.Sequential(torch.nn.Linear(2 * width + 2 * n_obj, width), torch.nn.GELU(),
                                        torch.nn.Linear(width, n_classes + 1))

    def forward(self, b, bands):
        f = torch.asinh(b["flux"] / 100.0)
        x = torch.stack([b["time"] / 100.0, f, torch.asinh(b["flux_err"] / 100.0)], -1)
        x = torch.cat([x, bands[b["band"]]], -1)
        h = self.point(x)
        m = b["mask"][..., None]
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~m, -1e4).max(1).values
        obj = torch.cat([b["features"] * b["features_mask"], b["features_mask"].float()], -1)
        out = self.head(torch.cat([mean, mx, obj], -1))
        return out[:, :-1], out[:, -1]


def _balanced_accuracy(pred, y):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def train_tiny(ex, device="cpu", epochs=12, **kw):
    """Train the test-only model on class and redshift; returns (balanced accuracy, chance, z MSE, z variance)."""
    torch.manual_seed(0)
    train = make_loader(ex, "train", balance=["class"], **kw)
    test = make_loader(ex, "test", **kw)
    bands, present, _ = band_table(train, device=device)
    bands = bands * present
    n_cls = len(train.dataset.manifest["class_map"]["labels"])
    model = TinyModel(bands.shape[1], train.dataset.store.objects["object.features"].shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        for b in train:
            b = {k: v.to(device) for k, v in b.items()}
            logits, z = model(b, bands)
            loss = torch.nn.functional.cross_entropy(logits, b["class"]) + torch.nn.functional.mse_loss(z, b["redshift"])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    preds, ys, zs, zt = [], [], [], []
    with torch.no_grad():
        for b in test:
            b = {k: v.to(device) for k, v in b.items()}
            logits, z = model(b, bands)
            preds.append(logits.argmax(1).cpu())
            ys.append(b["class"].cpu())
            zs.append(z.cpu())
            zt.append(b["redshift"].cpu())
    p, y, z, t = (torch.cat(x).numpy() for x in (preds, ys, zs, zt))
    return _balanced_accuracy(p, y), 1 / len(np.unique(y)), float(np.mean((z - t) ** 2)), float(np.var(t))


def test_tiny_model_learns(ex):
    """The data must be learnable through the loader: class well above chance, redshift (from the photo-z input)
    better than guessing the mean."""
    acc, chance, mse, var = train_tiny(ex, batch_size=64)
    assert acc > 2.5 * chance, (acc, chance)
    assert mse < 0.3 * var, (mse, var)
