"""Views: several different looks at the same object in one batch, for self-supervised training (JEPA, contrastive).

A ``View`` is a list of transforms applied to its own copy of an object's points. ``make_loader(..., views=[...])``
(or ``multi_view_loader(loader, views)``) puts one dict per view in ``batch["views"]``. Each has the usual point
keys (``time``, ``flux``, ``band``, ``mask``, ``length``, ...) and::

    valid        [B]   the view has at least ``min_points`` points (and ``min_detections`` detections, and hidden
                       points if it hides any); use it to mask views of objects with too little data
    span         [B, 2]  first and last time in the view (to pick the matching part of the noiseless curve)
    bands        [B, n_bands]  which bands the view has points in
    time_shift, time_stretch, flux_scale  [B]   what the view's transforms did to times and fluxes

Ready-made views:

* ``GlobalLocalViews(n_global, n_local, ...)``: global views cover a long stretch of time and most surveys; local
  views a short stretch, or a few bands. ``overlap`` chooses where the local views lie: anywhere (``"any"``),
  inside the first global view (``"within"``), or outside it (``"outside"``).
* ``survey_split(...)``: context from some surveys and targets from others (by name, by property, or at random);
  see ``elynx_data.transforms.MaskBlocks``.

JEPA masks within one view: put ``MaskBlocks`` in its transforms. The hidden blocks come back as ``query_*``: give
the model's predictor only ``query_time`` and ``query_band``; the hidden fluxes are for the target encoder.

Seeds: every view of every batch has its own random numbers, from (seed, epoch, batch, view number). Ranks get
different objects, so their views differ too.
"""

from __future__ import annotations

from elynx_data.transforms import (
    CropDays,
    KeepBands,
    KeepSurveys,
    MaskBlocks,
    PointDropout,
    TimeShift,
)


class View:
    """One view: ``transforms`` applied to a copy of the points.

    ``relative_to`` (number of an earlier view) with ``overlap="within"`` or ``"outside"`` first keeps only the
    points inside (or outside) that view's time span."""

    def __init__(
        self,
        transforms=(),
        name: str | None = None,
        min_points: int = 1,
        min_detections: int = 0,
        relative_to: int | None = None,
        overlap: str = "within",
    ):
        if overlap not in ("within", "outside"):
            raise ValueError("overlap must be 'within' or 'outside'")
        self.transforms, self.name = list(transforms), name
        self.min_points, self.min_detections = int(min_points), int(min_detections)
        self.relative_to, self.overlap = relative_to, overlap

    def __repr__(self):
        return f"View({self.name or ''}: {self.transforms})"


def GlobalLocalViews(  # noqa: N802  (a public name that reads like a class)
    n_global: int = 2,
    n_local: int = 4,
    global_days=(80.0, 130.0),
    local_days=(5.0, 20.0),
    local_bands=None,
    local_surveys=None,
    point_dropout: float = 0.1,
    time_shift: float = 0.0,
    overlap: str = "any",
    min_points: int = 3,
    min_detections: int = 0,
) -> list[View]:
    """Global views (long stretch of ``global_days``, all surveys, some points dropped) and local views (short
    stretch of ``local_days``, optionally only ``local_bands`` = (low, high) bands or ``local_surveys`` = (low, high)
    surveys). Sizes are in days; for sizes in points use ``View([KeepPoints((lo, hi))])``."""
    if overlap not in ("any", "within", "outside"):
        raise ValueError("overlap must be 'any', 'within' or 'outside'")
    if overlap != "any" and n_global < 1:
        raise ValueError("overlap 'within' or 'outside' needs a global view")
    views = []
    for k in range(n_global):
        tf = [CropDays(global_days)]
        if point_dropout:
            tf.append(PointDropout(point_dropout, min_keep=min_points))
        if time_shift:
            tf.append(TimeShift(time_shift))
        views.append(View(tf, f"global{k}", min_points, min_detections))
    for k in range(n_local):
        tf = [CropDays(local_days)]
        if local_bands is not None:
            tf.append(KeepBands(n=local_bands))
        if local_surveys is not None:
            tf.append(KeepSurveys(n=local_surveys))
        if time_shift:
            tf.append(TimeShift(time_shift))
        rel = 0 if overlap != "any" else None
        views.append(
            View(
                tf,
                f"local{k}",
                min_points,
                min_detections,
                relative_to=rel,
                overlap=overlap if overlap != "any" else "within",
            )
        )
    return views


def survey_split(targets=None, where=None, n_targets: int = 1, min_context: int = 3) -> MaskBlocks:
    """Hide whole surveys as targets: the named ``targets`` (e.g. ``["EUCLID", "JWST"]``), those where
    ``where(card)`` is True (e.g. ``lambda c: c is not None and c.info["site"] == "space"``), or ``n_targets``
    random ones. The rest is the context. Objects with only one survey have no targets (``valid`` is False)."""
    return MaskBlocks(
        by="survey", n_blocks=n_targets, min_context=min_context, targets=targets, where=where
    )
