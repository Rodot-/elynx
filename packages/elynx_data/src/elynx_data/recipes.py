"""Ready-made loaders by use case. Each returns {"train": ..., "val": ..., "test": ...} loaders with sensible
settings; every setting can be changed with keyword arguments (they go to ``make_loader``)::

    classify(export)     class target; training balanced by class (at most 10 uses of an object per epoch), batches
                         grouped by length, light survey dropout
    redshift(export)     redshift target; training balanced over redshift bins
    forecast(export)     hide every point after a random time 0-30 days after the anchor (``query_*``); all splits
    jepa(export)         two global and four local views per object, each local view with time blocks hidden as
                         JEPA targets; for self-supervised training (no labels used)

No models or losses are included: those are yours.
"""

from __future__ import annotations

from elynx_data.balance import Balance
from elynx_data.transforms import Forecast, MaskBlocks
from elynx_data.views import GlobalLocalViews, View

_BATCH = {"batch_size": None, "max_points": 65536, "bucket": True}


def _three(export_dir, train_kw, eval_kw, kw):
    from elynx_data.torch_data import make_loader

    train = {**_BATCH, **train_kw, **kw}
    ev = {
        **_BATCH,
        **eval_kw,
        **{k: v for k, v in kw.items() if k not in ("balance", "survey_dropout", "band_dropout")},
    }
    return {
        "train": make_loader(export_dir, "train", **train),
        "val": make_loader(export_dir, "val", **ev),
        "test": make_loader(export_dir, "test", **ev),
    }


def classify(export_dir, **kw) -> dict:
    return _three(
        export_dir,
        {
            "targets": ["class"],
            "balance": Balance(by=["class"], max_repeat=10),
            "survey_dropout": 0.1,
        },
        {"targets": ["class"]},
        kw,
    )


def redshift(export_dir, z_bins: int = 10, **kw) -> dict:
    return _three(
        export_dir,
        {
            "targets": ["redshift"],
            "balance": Balance(by=["redshift"], z_bins=z_bins, max_repeat=10),
        },
        {"targets": ["redshift"]},
        kw,
    )


def forecast(export_dir, days=(0.0, 30.0), min_context: int = 3, **kw) -> dict:
    tf = [Forecast(days, min_context)]
    return _three(
        export_dir, {"targets": [], "transforms": tf}, {"targets": [], "transforms": tf}, kw
    )


def jepa(export_dir, n_global: int = 2, n_local: int = 4, block_days=(5.0, 15.0), **kw) -> dict:
    views = GlobalLocalViews(n_global, n_local, overlap="within")
    views = [
        v
        if v.name.startswith("global")
        else View(
            v.transforms + [MaskBlocks("time", 1, block_days, min_context=2)],
            v.name,
            v.min_points,
            relative_to=v.relative_to,
            overlap=v.overlap,
        )
        for v in views
    ]
    base = {"targets": [], "views": views, "keep_base": False}
    return _three(export_dir, base, base, kw)
