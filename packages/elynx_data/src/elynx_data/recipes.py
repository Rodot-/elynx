"""Ready-made loaders by use case.

Each returns {"train": ..., "val": ..., "test": ...} loaders with sensible settings; every
setting can be changed with keyword arguments (they go to ``make_loader``)::

    classify(export)   class target; training balanced by class (at most 10 uses of
                       an object per epoch), light survey dropout
    redshift(export)   redshift target; training balanced over redshift bins
    forecast(export)   hide every point after a random time 0-30 days after the
                       anchor (``query_*``), in all splits
    jepa(export)       two global and four local views per object, each local view
                       with time blocks hidden as JEPA targets; for self-supervised
                       training (no labels used)
    cross_survey(export)  classification trained on some made-up surveys, validated
                       and tested on made-up surveys it never saw, and tested on the
                       real surveys (returns train, val, test_seen, test_unseen,
                       test_real)

No models or losses are included: those are yours.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from elynx_data.balance import Balance
from elynx_data.transforms import Forecast, MaskBlocks
from elynx_data.views import GlobalLocalViews, View

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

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


def classify(export_dir: str | Path, **kw: Any) -> dict:
    """Loaders for classification.

    Parameters
    ----------
    export_dir : str or Path
        An export with a class target.
    **kw
        Settings for :func:`~elynx_data.torch_data.make_loader`; they replace the defaults.

    Returns
    -------
    dict of str to Loader
        ``train``, ``val`` and ``test``. Batches hold up to 65,536 padded points, grouped by
        length. Balancing and dropout are for training only.
    """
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


def redshift(export_dir: str | Path, z_bins: int = 10, **kw: Any) -> dict:
    """Loaders for redshift estimates.

    Parameters
    ----------
    export_dir : str or Path
        An export with a redshift target.
    z_bins : int, default 10
        Training is balanced over this many redshift bins.
    **kw
        Settings for :func:`~elynx_data.torch_data.make_loader`; they replace the defaults.

    Returns
    -------
    dict of str to Loader
        ``train``, ``val`` and ``test``. Batches hold up to 65,536 padded points, grouped by
        length. Balancing and dropout are for training only.
    """
    return _three(
        export_dir,
        {
            "targets": ["redshift"],
            "balance": Balance(by=["redshift"], z_bins=z_bins, max_repeat=10),
        },
        {"targets": ["redshift"]},
        kw,
    )


def forecast(
    export_dir: str | Path,
    days: tuple[float, float] = (0.0, 30.0),
    min_context: int = 3,
    **kw: Any,
) -> dict:
    """Loaders for forecasting: the points after a random time are hidden (``query_*``).

    Parameters
    ----------
    export_dir : str or Path
    days : tuple of float, default (0.0, 30.0)
        The cut is at a random time in (low, high) days after the anchor.
    min_context : int, default 3
        At least this many points stay visible.
    **kw
        Settings for :func:`~elynx_data.torch_data.make_loader`; they replace the defaults.

    Returns
    -------
    dict of str to Loader
        ``train``, ``val`` and ``test``. Batches hold up to 65,536 padded points, grouped by
        length. Balancing and dropout are for training only.
    """
    tf = [Forecast(days, min_context)]
    return _three(
        export_dir, {"targets": [], "transforms": tf}, {"targets": [], "transforms": tf}, kw
    )


def jepa(
    export_dir: str | Path,
    n_global: int = 2,
    n_local: int = 4,
    block_days: tuple[float, float] = (5.0, 15.0),
    **kw: Any,
) -> dict:
    """Loaders for self-supervised (JEPA-style) training; no labels are used.

    Parameters
    ----------
    export_dir : str or Path
    n_global : int, default 2
        Global views (see :func:`~elynx_data.views.GlobalLocalViews`).
    n_local : int, default 4
        Local views, inside the first global view, each with one time block hidden.
    block_days : tuple of float, default (5.0, 15.0)
        (low, high) length of the hidden blocks.
    **kw
        Settings for :func:`~elynx_data.torch_data.make_loader`; they replace the defaults.

    Returns
    -------
    dict of str to Loader
        ``train``, ``val`` and ``test``. Batches hold up to 65,536 padded points, grouped by
        length. Balancing and dropout are for training only.
    """
    views = GlobalLocalViews(n_global, n_local, overlap="within")
    views = [
        v
        if (v.name or "").startswith("global")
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


def cross_survey(
    export_dir: str | Path,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
    **kw: Any,
) -> dict:
    """Loaders for training on made-up surveys and testing on unseen and real ones.

    The made-up surveys of the export (cards with ``made_up: true``) are split with
    :func:`~elynx_data.splits.split_surveys`. Training uses the training surveys (balanced by
    class, at most 10 uses of an object per epoch), validation the validation surveys, and the
    test objects are seen three ways: with the training surveys, with the unseen test surveys,
    and with only the real surveys.

    Parameters
    ----------
    export_dir : str or Path
        An export with a class target and made-up surveys.
    fractions : tuple of float, default (0.6, 0.2, 0.2)
        Shares of the made-up surveys for train, val and test.
    seed : int, default 0
        Seed of the survey split.
    **kw
        Settings for :func:`~elynx_data.torch_data.make_loader`; they replace the defaults.

    Returns
    -------
    dict
        Loaders ``train``, ``val``, ``test_seen``, ``test_unseen`` and ``test_real``, and
        ``surveys`` (the survey split).

    Raises
    ------
    ValueError
        If the export has no made-up surveys.
    """
    from elynx_data.splits import split_surveys
    from elynx_data.torch_data import cross_survey as _cross
    from elynx_data.torch_data import make_loader

    parts = split_surveys(
        export_dir,
        fractions,
        seed,
        where=lambda s, c: bool(getattr(c, "info", {}).get("made_up")),
    )
    if not parts["train"]:
        raise ValueError("the export has no made-up surveys (cards with made_up: true)")
    train = {**_BATCH, "balance": Balance(by=["class"], max_repeat=10), **kw}
    out = _cross(export_dir, parts["train"], parts["test"], val_surveys=parts["val"], **train)
    ev = {
        **_BATCH,
        **{k: v for k, v in kw.items() if k not in ("balance", "survey_dropout", "band_dropout")},
    }
    if parts["other"]:
        out["test_real"] = make_loader(export_dir, "test", surveys=parts["other"], **ev)
    out["surveys"] = parts
    return out
