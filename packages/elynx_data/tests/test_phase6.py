"""Phase 6: more augmentations, views, JEPA masks, ready-made loaders."""

import numpy as np
import pytest
import torch
from test_phase5 import made  # noqa: F401  (export with the noiseless target)

from elynx_data import make_loader, multi_view_loader, recipes, to_device
from elynx_data.transforms import (
    CropDays,
    Gaps,
    KeepBands,
    KeepPoints,
    KeepSurveys,
    MaskBlocks,
    Redshift,
)
from elynx_data.views import GlobalLocalViews, View, survey_split


def _pts(b, r, prefix="", cols=("time", "flux")):
    m = b[prefix + "mask"][r]
    return sorted(zip(*[b[prefix + c][r][m].tolist() for c in cols], strict=True))


def _pairs(loader, transforms, seed=3, **kw):
    raw = next(iter(make_loader(loader, "train", batch_size=64, seed=seed, **kw)))
    new = next(
        iter(make_loader(loader, "train", batch_size=64, seed=seed, transforms=transforms, **kw))
    )
    return raw, new


def test_gaps_crops_and_runs(ex):
    raw, b = _pairs(ex, [Gaps(2, (10, 30))])
    removed = 0
    for r in range(64):
        full, kept = _pts(raw, r), _pts(b, r)
        assert set(kept) <= set(full) and len(kept) >= 1
        removed += len(full) - len(kept)
    assert removed > 0
    raw, b = _pairs(ex, [CropDays((5, 12))])
    assert all(_pts(b, r)[-1][0] - _pts(b, r)[0][0] <= 12 + 1e-3 for r in range(64))
    raw, b = _pairs(ex, [KeepPoints((4, 9))])
    for r in range(64):
        full, kept = _pts(raw, r), _pts(b, r)
        assert min(4, len(full)) <= len(kept) <= 9
        i = full.index(kept[0])
        assert full[i : i + len(kept)] == kept  # a run of consecutive points


def test_keep_bands_and_surveys(ex):
    names = make_loader(ex, "train").dataset.band_names
    raw, b = _pairs(ex, [KeepBands(n=(1, 1))])
    for r in range(64):
        assert len(set(b["band"][r][b["mask"][r]].tolist())) == 1
    raw, b = _pairs(
        ex, [KeepBands(where=lambda row: row["pivot_A"] is not None and row["pivot_A"] > 5500)]
    )
    red = {k for k, n in enumerate(names) if n.endswith(":r")}
    assert set(b["band"][b["mask"]].tolist()) <= red
    raw, b = _pairs(ex, [KeepSurveys(names=["ZTF"])])
    surveys = make_loader(ex, "train").dataset.surveys
    for r in range(64):
        had = set(raw["survey"][r][raw["mask"][r]].tolist())
        got = set(b["survey"][r][b["mask"][r]].tolist())
        assert got == ({surveys.index("ZTF")} if surveys.index("ZTF") in had else had)
    raw, b = _pairs(ex, [KeepSurveys(n=(1, 1))])
    assert all(len(set(b["survey"][r][b["mask"][r]].tolist())) == 1 for r in range(64))


def test_redshift_augmentation(made):  # noqa: F811
    kw = {"targets": ["redshift", "noiseless"], "batch_size": 64, "seed": 5}
    raw = next(iter(make_loader(made["ex"], "train", **kw)))
    b = next(iter(make_loader(made["ex"], "train", transforms=[Redshift(0.3)], **kw)))
    z, z2 = raw["redshift"], b["redshift"]
    assert (z2 - z).abs().max() <= 0.3 + 1e-6 and (z2 != z).any() and (z2 >= 0.01 - 1e-6).all()
    stretch = (1 + z2) / (1 + z)
    m = raw["mask"]
    assert torch.allclose(b["time"][m], (raw["time"] * stretch[:, None])[m], rtol=1e-5, atol=1e-4)
    assert torch.allclose(
        b["true_time"], raw["true_time"] * stretch[:, None], rtol=1e-5, atol=1e-4
    )
    # fainter where moved further away: noiseless curve scaled, errors unchanged
    has = raw["true_flux"].sum((1, 2)) > 0  # objects with a noiseless curve
    ratio = b["true_flux"].sum((1, 2))[has] / raw["true_flux"].sum((1, 2))[has]
    further = z2 > z
    assert (ratio[further[has]] < 1).all() and (ratio[(z2 < z)[has]] > 1).all()
    fainter = further[:, None].expand_as(m) & m
    assert torch.equal(b["flux_err"][fainter], raw["flux_err"][fainter])
    assert Redshift.approximate


def test_mask_blocks_hide_without_leaking(ex):
    raw = next(iter(make_loader(ex, "train", batch_size=64, seed=2)))
    for tf in (
        MaskBlocks("time", 2, (5, 15), min_context=3),
        MaskBlocks("band", 1),
        MaskBlocks("survey", 1),
        survey_split(["ZTF"]),
    ):
        b = next(iter(make_loader(ex, "train", batch_size=64, seed=2, transforms=[tf])))
        hidden_any = 0
        for r in range(64):
            full, ctx, q = _pts(raw, r), _pts(b, r), _pts(b, r, "query_")
            assert not set(ctx) & set(q)  # no target point (or flux) is in the context
            assert sorted(ctx + q) == full and len(ctx) >= min(3, len(full))
            hidden_any += len(q)
            qb = b["query_block"][r][b["query_mask"][r]]
            assert ((qb >= 0) & (qb < tf.n_blocks)).all()
            # whole bands / surveys: context and targets share none
            if tf.by in (
                "band",
                "survey",
            ):
                col = "band" if tf.by == "band" else "survey"
                cset = set(b[col][r][b["mask"][r]].tolist())
                qset = set(b["query_" + col][r][b["query_mask"][r]].tolist())
                assert not cset & qset
        assert hidden_any > 0
    b = next(
        iter(make_loader(ex, "train", batch_size=64, seed=2, transforms=[survey_split(["ZTF"])]))
    )
    ztf = make_loader(ex, "train").dataset.surveys.index("ZTF")
    assert (b["query_survey"][b["query_mask"]] == ztf).all() and not (
        b["survey"][b["mask"]] == ztf
    ).any()
    b = next(
        iter(
            make_loader(
                ex, "train", batch_size=64, seed=2, transforms=[MaskBlocks("time", overlap=True)]
            )
        )
    )
    assert all(_pts(b, r) == _pts(raw, r) for r in range(64)) and b["query_mask"].any()
    with pytest.raises(ValueError, match="by='band'"):
        MaskBlocks("time", targets=["ZTF"])


def test_global_local_views(ex):
    views = GlobalLocalViews(
        2, 3, global_days=(60, 100), local_days=(5, 15), local_bands=(1, 1), overlap="within"
    )
    b = next(iter(make_loader(ex, "train", batch_size=64, seed=1, views=views)))
    assert len(b["views"]) == 5 and "flux" in b  # base points kept by default
    g0 = b["views"][0]
    for v in b["views"][2:]:
        for r in range(64):
            t = v["time"][r][v["mask"][r]]
            if len(t):
                assert g0["span"][r, 0] <= t.min() and t.max() <= g0["span"][r, 1]
                assert len(set(v["band"][r][v["mask"][r]].tolist())) == 1
                assert v["span"][r, 1] - v["span"][r, 0] <= 15 + 1e-3
    for r in range(64):
        assert set(_pts(g0, r)) <= set(_pts(b, r))
    # two views differ
    assert not torch.equal(b["views"][0]["length"], b["views"][1]["length"]) or not torch.equal(
        b["views"][0]["time"], b["views"][1]["time"]
    )
    out = next(
        iter(
            make_loader(
                ex,
                "train",
                batch_size=64,
                seed=1,
                views=GlobalLocalViews(1, 2, overlap="outside", local_days=(3, 8)),
            )
        )
    )
    g0 = out["views"][0]
    for v in out["views"][1:]:
        for r in range(64):
            t = v["time"][r][v["mask"][r]]
            assert ((t < g0["span"][r, 0]) | (t > g0["span"][r, 1])).all()
    # objects without enough data are flagged, not dropped
    v = next(
        iter(
            make_loader(
                ex, "train", batch_size=64, views=[View([KeepPoints((2, 2))], min_points=3)]
            )
        )
    )
    assert not v["views"][0]["valid"].any()
    lean = next(iter(make_loader(ex, "train", batch_size=8, views=views, keep_base=False)))
    assert "flux" not in lean and len(lean["views"]) == 5


def test_views_are_repeatable_and_seeded(ex):
    views = GlobalLocalViews(1, 2, local_surveys=(1, 1)) + [View([MaskBlocks("time", 2)])]
    a = make_loader(ex, "train", batch_size=40, seed=4, views=views)
    w = make_loader(ex, "train", batch_size=40, seed=4, views=views, num_workers=2)
    for x, y in zip(a, w, strict=True):
        for vx, vy in zip(x["views"], y["views"], strict=True):
            assert all(torch.equal(vx[k], vy[k]) for k in vx)
    # the same object at two places in an epoch (as on two ranks, or repeated by balancing) gets
    # different views
    ds = a.dataset
    one, two = ds.__getitems__([(0, 0, 5)]), ds.__getitems__([(0, 0, 6)])
    assert any(
        not torch.equal(p["time"], q["time"])
        for p, q in zip(one["views"], two["views"], strict=True)
    )
    # ranks see different objects, hence different views
    r0 = next(
        iter(make_loader(ex, "train", batch_size=40, seed=4, views=views, rank=0, world_size=2))
    )
    r1 = next(
        iter(make_loader(ex, "train", batch_size=40, seed=4, views=views, rank=1, world_size=2))
    )
    assert not set(r0["index"].tolist()) & set(r1["index"].tolist())


def test_very_short_light_curves(ex):
    views = GlobalLocalViews(1, 2, min_points=1) + [View([MaskBlocks("time", 1, min_context=1)])]
    b = next(
        iter(make_loader(ex, "train", batch_size=64, transforms=[KeepPoints((1, 2))], views=views))
    )
    assert (b["length"] >= 1).all() and b["length"].min() <= 2
    jv = b["views"][-1]
    assert not jv["valid"][b["length"] == 1].any()  # one point: nothing to hide it from
    for v in b["views"]:
        assert v["mask"].shape[0] == 64


def test_multi_view_loader_and_recipes(ex):
    base = make_loader(ex, "train", batch_size=32, seed=8)
    mv = multi_view_loader(base, GlobalLocalViews(1, 1), keep_base=False)
    for x, y in zip(base, mv, strict=True):
        assert torch.equal(x["index"], y["index"]) and "flux" not in y
    for name in ("classify", "redshift", "forecast", "jepa"):
        loaders = getattr(recipes, name)(ex)
        assert set(loaders) == {"train", "val", "test"}
        b = next(iter(loaders["train"]))
        if name == "classify":
            assert "class" in b and "redshift" not in b
        if name == "forecast":
            assert "query_flux" in b
        if name == "jepa":
            assert len(b["views"]) == 6 and "class" not in b
            for v in b["views"][2:]:
                for r in range(len(b["index"])):
                    assert not set(_pts(v, r)) & set(_pts(v, r, "query_"))


def test_to_device_nested(ex):
    b = next(iter(make_loader(ex, "train", batch_size=4, views=GlobalLocalViews(1, 1))))
    c = to_device(b, "cpu")
    assert torch.equal(c["views"][0]["flux"], b["views"][0]["flux"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_views_on_the_gpu(ex):
    views = GlobalLocalViews(1, 2, local_bands=(1, 2)) + [View([MaskBlocks("band", 1)])]
    kw = {"batch_size": 32, "seed": 6, "views": views}
    for x, y in zip(
        make_loader(ex, "train", **kw),
        make_loader(ex, "train", in_memory="cuda", **kw),
        strict=True,
    ):
        for vx, vy in zip(x["views"], y["views"], strict=True):
            for k in vx:
                assert torch.allclose(vx[k].float(), vy[k].cpu().float(), atol=1e-4), k


def test_speed_with_many_views(ex):
    """Eight views per object stay usable: well under a second per batch on a small export."""
    import time

    views = GlobalLocalViews(2, 6, local_bands=(1, 2)) + [View([MaskBlocks("time", 2)])]
    loader = make_loader(ex, "train", batch_size=128, views=views, keep_base=False)
    t0 = time.perf_counter()
    n = sum(1 for _ in loader)
    assert (time.perf_counter() - t0) / n < 1.0
    assert np.isfinite(n)
