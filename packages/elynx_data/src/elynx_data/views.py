"""Views: several different looks at the same object in one batch, for self-supervised training.

For JEPA and contrastive training. A :class:`View` is a list of transforms applied to its own
copy of an object's points. ``make_loader(..., views=[...])`` (or
``multi_view_loader(loader, views)``) puts one dict per view in ``batch["views"]``. Each has
the usual point keys (``time``, ``flux``, ``band``, ``mask``, ``length``, ...) and::

    valid         [B]           the view has at least ``min_points`` points (and
                                ``min_detections`` detections, and hidden points if it
                                hides any); use it to mask views of objects with too
                                little data
    span          [B, 2]        first and last time in the view (to pick the matching
                                part of the noiseless curve)
    bands         [B, n_bands]  which bands the view has points in
    time_shift, time_stretch, flux_scale
                  [B]           what the view's transforms did to times and fluxes

Ready-made views:

* :func:`GlobalLocalViews`: global views cover a long stretch of time and most surveys;
  local views a short stretch, or a few bands.
* :func:`survey_split`: context from some surveys and targets from others (by name, by
  property, or at random).

JEPA masks within one view: put :class:`~elynx_data.transforms.MaskBlocks` in its transforms.
The hidden blocks come back as ``query_*``: give the model's predictor only ``query_time`` and
``query_band``; the hidden fluxes are for the target encoder.

Seeds: every view of every batch has its own random numbers, from (seed, epoch, batch, view
number). Ranks get different objects, so their views differ too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from elynx_data.transforms import (
    CropDays,
    KeepBands,
    KeepSurveys,
    MaskBlocks,
    PointDropout,
    TimeShift,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from elynx_data.transforms import Transform


class View:
    """One view: transforms applied to a copy of the points.

    Parameters
    ----------
    transforms : list of Transform, default ()
        Run in order on the view's copy.
    name : str, optional
        A name for printing.
    min_points : int, default 1
        Objects with fewer points in the view are marked not ``valid``.
    min_detections : int, default 0
        Objects with fewer detections in the view are marked not ``valid`` (needs the
        ``detected`` point column).
    relative_to : int, optional
        Number of an earlier view. First keep only the points inside (or outside) that view's
        time span.
    overlap : {"within", "outside"}, default "within"
        Inside or outside, for ``relative_to``.

    Raises
    ------
    ValueError
        For another ``overlap``.
    """

    def __init__(
        self,
        transforms: Iterable[Transform] = (),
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
    global_days: tuple[float, float] = (80.0, 130.0),
    local_days: tuple[float, float] = (5.0, 20.0),
    local_bands: tuple[int, int] | None = None,
    local_surveys: tuple[int, int] | None = None,
    point_dropout: float = 0.1,
    time_shift: float = 0.0,
    overlap: str = "any",
    min_points: int = 3,
    min_detections: int = 0,
) -> list[View]:
    """Global and local views, as in DINO-style training.

    Sizes are in days; for sizes in points use ``View([KeepPoints((lo, hi))])``.

    Parameters
    ----------
    n_global : int, default 2
        Global views: a long stretch, all surveys, some points dropped.
    n_local : int, default 4
        Local views: a short stretch, optionally only a few bands or surveys.
    global_days : tuple of float, default (80.0, 130.0)
        (low, high) length of the global views.
    local_days : tuple of float, default (5.0, 20.0)
        (low, high) length of the local views.
    local_bands : tuple of int, optional
        Keep a random (low, high) number of bands in local views.
    local_surveys : tuple of int, optional
        Keep a random (low, high) number of surveys in local views.
    point_dropout : float, default 0.1
        Chance of leaving out each point of a global view.
    time_shift : float, default 0.0
        Shift each view's times by up to this many days.
    overlap : {"any", "within", "outside"}, default "any"
        Where the local views lie: anywhere, inside the first global view, or outside it.
    min_points : int, default 3
        Objects with fewer points in a view are marked not ``valid`` there.
    min_detections : int, default 0
        The same, for detections.

    Returns
    -------
    list of View
        The global views first.

    Raises
    ------
    ValueError
        For an unknown ``overlap``, or ``"within"`` / ``"outside"`` without a global view.
    """
    if overlap not in ("any", "within", "outside"):
        raise ValueError("overlap must be 'any', 'within' or 'outside'")
    if overlap != "any" and n_global < 1:
        raise ValueError("overlap 'within' or 'outside' needs a global view")
    views: list[View] = []
    for k in range(n_global):
        tf: list[Transform] = [CropDays(global_days)]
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


def survey_split(
    targets: Iterable[str] | None = None,
    where: Callable[[object], bool] | None = None,
    n_targets: int = 1,
    min_context: int = 3,
) -> MaskBlocks:
    """Hide whole surveys as targets; the rest is the context.

    Objects with only one survey have no targets (their ``valid`` is False).

    Parameters
    ----------
    targets : list of str, optional
        Hide these surveys (e.g. ``["EUCLID", "JWST"]``).
    where : callable, optional
        Hide the surveys where ``where(card)`` is True, e.g.
        ``lambda c: c is not None and c.info["site"] == "space"``.
    n_targets : int, default 1
        Otherwise hide this many random surveys.
    min_context : int, default 3
        At least this many points stay in the context.

    Returns
    -------
    MaskBlocks
        A transform; put it in a :class:`View` or in ``transforms``.
    """
    return MaskBlocks(
        by="survey", n_blocks=n_targets, min_context=min_context, targets=targets, where=where
    )
