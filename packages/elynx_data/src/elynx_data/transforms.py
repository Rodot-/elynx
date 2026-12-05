"""Changes to the points of a batch, made while it is built.

Augmentations, early-time cuts, and hiding points as targets (interpolation, forecasting,
JEPA). Pass a list to ``make_loader(..., transforms=[...])``, or use them in a
:class:`~elynx_data.views.View`. They run in that order, on the CPU or the GPU, before the batch
is padded. They are seeded by (seed, epoch, batch), so the same seed gives the same batches.

Augmentations (training only)::

    PointDropout(p)       leave out each point with chance p
    TimeShift(days)       shift all times of an object by the same random amount
    TimeCrop(days)        keep ``days`` of the light curve, from a random point
    CropDays(days)        the same, with a random length in (low, high) days
    KeepPoints(n)         keep a run of (low, high) consecutive points
    Gaps(n, days)         remove ``n`` random stretches of time
    KeepBands(n, where)   keep only some bands
    KeepSurveys(...)      keep only some surveys
    AddNoise(scale)       add noise of up to ``scale`` x flux_err
    FluxScale(mag)        make an object brighter or fainter by up to ``mag`` magnitudes
    Redshift(dz_max)      move an object to a new redshift (approximate)

Early-time data::

    Truncate(days)        keep the points up to a random time after the anchor

Transforms that hide points (at most one per loader or view). The hidden points go to
``query_*`` keys of the batch (``query_time``, ``query_band``, ``query_flux``, ...,
``query_mask``) and are not in the inputs::

    Interpolate(fraction) hide a random share of the points
    Forecast(days)        hide every point after a random time
    MaskBlocks(by, ...)   hide blocks of time, whole bands or whole surveys (JEPA)

Each transform lists the targets it makes untrue in ``breaks``: ``FluxScale`` changes the
brightness, so the redshift no longer matches it. A loader refuses such a pair unless
``allow_broken_targets=True``. ``TimeShift``, ``FluxScale`` and ``Redshift`` are applied to
the ``noiseless`` target as well, so it stays true.

Your own transform: subclass :class:`Transform` and write ``__call__(self, fb, rng)``. It
changes ``fb`` (a :class:`FlatBatch`) and returns it. Use only torch operations on its
tensors, and ``rng`` (a numpy Generator) for random numbers.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


@dataclasses.dataclass
class FlatBatch:
    """The points of a batch end to end, before padding.

    Transforms receive one and return it.

    Parameters
    ----------
    points : dict of str to torch.Tensor
        Column -> [N] values.
    owner : torch.Tensor
        [N] object row of each point. Points of one object are together, in time order.
    n : int
        Number of objects.
    time_shift, flux_scale : torch.Tensor
        [n] what was done to each object's times and fluxes so far (see ``time_stretch``).
    query : dict of str to torch.Tensor, optional
        Hidden points (interpolation, forecasting and JEPA targets).
    query_owner : torch.Tensor, optional
        [N_query] object row of each hidden point.
    time_stretch : torch.Tensor, optional
        [n] new time = time_stretch x old time + time_shift; new flux = flux_scale x old flux.
        Default: ones.
    extra : dict, default {}
        Other per-object values (e.g. ``redshift`` when the export has it).
    info : dict, default {}
        The dataset's band and survey tables, for transforms that choose bands or surveys.
    """

    points: dict
    owner: torch.Tensor
    n: int
    time_shift: torch.Tensor
    flux_scale: torch.Tensor
    query: dict | None = None
    query_owner: torch.Tensor | None = None
    # always a tensor once made: __post_init__ fills in ones when it is not given
    time_stretch: torch.Tensor = None  # type: ignore[assignment]
    extra: dict = dataclasses.field(default_factory=dict)
    info: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if self.time_stretch is None:
            self.time_stretch = torch.ones_like(self.time_shift)

    def clone(self) -> FlatBatch:
        """A copy whose points can be changed without changing this one (used for views).

        Returns
        -------
        FlatBatch
        """
        return FlatBatch(
            {c: v.clone() for c, v in self.points.items()},
            self.owner.clone(),
            self.n,
            self.time_shift.clone(),
            self.flux_scale.clone(),
            None if self.query is None else {c: v.clone() for c, v in self.query.items()},
            None if self.query_owner is None else self.query_owner.clone(),
            self.time_stretch.clone(),
            dict(self.extra),
            self.info,
        )

    @property
    def device(self) -> torch.device:
        """The device the points are on."""
        return self.owner.device

    def counts(self) -> torch.Tensor:
        """Number of points of each object.

        Returns
        -------
        torch.Tensor
            [n].
        """
        return torch.bincount(self.owner, minlength=self.n)

    def starts(self) -> torch.Tensor:
        """Index of each object's first point.

        Returns
        -------
        torch.Tensor
            [n].
        """
        c = self.counts()
        return torch.cumsum(c, 0) - c

    def rank(self) -> torch.Tensor:
        """Position of each point within its object (0, 1, 2, ...).

        Returns
        -------
        torch.Tensor
            [N].
        """
        return torch.arange(len(self.owner), device=self.device) - self.starts()[self.owner]

    def per_object(self, values: np.ndarray | Iterable[float]) -> torch.Tensor:
        """Put numpy values on the batch's device as a tensor.

        Parameters
        ----------
        values : array-like

        Returns
        -------
        torch.Tensor
        """
        return torch.as_tensor(np.asarray(values), device=self.device)

    def keep(self, keep: torch.Tensor) -> FlatBatch:
        """Keep only some points.

        Parameters
        ----------
        keep : torch.Tensor
            [N] bool; True keeps the point.

        Returns
        -------
        FlatBatch
            This batch, changed.
        """
        self.points = {c: v[keep] for c, v in self.points.items()}
        self.owner = self.owner[keep]
        return self

    def hide(self, hide: torch.Tensor, keep_visible: bool = False) -> FlatBatch:
        """Move points to ``query``, the hidden points.

        Parameters
        ----------
        hide : torch.Tensor
            [N] bool; True hides the point.
        keep_visible : bool, default False
            Copy the points instead, so they stay in the inputs too.

        Returns
        -------
        FlatBatch
            This batch, changed.

        Raises
        ------
        ValueError
            If points were already hidden (only one transform may hide points).
        """
        if self.query is not None:
            raise ValueError(
                "only one transform can hide points (Interpolate, Forecast or MaskBlocks)"
            )
        self.query = {c: v[hide] for c, v in self.points.items()}
        self.query_owner = self.owner[hide]
        return self if keep_visible else self.keep(~hide)

    def present(self, column_of_point: torch.Tensor, n_values: int) -> torch.Tensor:
        """Which values (e.g. band numbers) each object has points in.

        Parameters
        ----------
        column_of_point : torch.Tensor
            [N] integer value of each point.
        n_values : int
            Number of possible values.

        Returns
        -------
        torch.Tensor
            [n, n_values] bool.
        """
        out = torch.zeros((self.n, n_values), dtype=torch.bool, device=self.device)
        out[self.owner, column_of_point] = True
        return out


def _protect(fb: FlatBatch, score: torch.Tensor, n_keep: int) -> torch.Tensor:
    """True for the ``n_keep`` points of each object with the highest ``score``."""
    if n_keep <= 0 or not len(score):
        return torch.zeros_like(score, dtype=torch.bool)
    # by object, then highest score first (score in [0, 1))
    key = fb.owner.double() * 4.0 - score.double()
    order = torch.argsort(key)
    pos = torch.empty_like(order)
    pos[order] = torch.arange(len(order), device=fb.device)
    return (pos - fb.starts()[fb.owner]) < n_keep


def _uniform(rng, n, size=None) -> np.ndarray:
    return rng.random(n if size is None else (n, size))


class Transform:
    """Base class of transforms.

    Attributes
    ----------
    breaks : frozenset of str
        Targets the transform makes untrue (e.g. ``{"redshift"}``).
    hides : bool
        True if it moves points to ``query`` (only one such transform per loader or view).
    approximate : bool
        True if the result is only roughly what a real observation would give.
    """

    breaks: frozenset = frozenset()
    hides = False
    approximate = False  # True: the result is only roughly what a real observation would give

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        """Change a batch.

        Parameters
        ----------
        fb : FlatBatch
            The batch; it may be changed in place.
        rng : numpy.random.Generator
            The only source of random numbers, so batches can be repeated.

        Returns
        -------
        FlatBatch
        """
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={v}' for k, v in vars(self).items())})"


class PointDropout(Transform):
    """Leave out each point with chance ``p``.

    Parameters
    ----------
    p : float
        Chance of leaving out a point.
    min_keep : int, default 1
        At least this many points of each object stay.
    """

    def __init__(self, p: float, min_keep: int = 1):
        self.p, self.min_keep = float(p), int(min_keep)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        u = fb.per_object(_uniform(rng, len(fb.owner))).float()
        return fb.keep((u >= self.p) | _protect(fb, u, self.min_keep))


class TimeShift(Transform):
    """Shift all times of an object by the same random amount in [-days, days].

    Parameters
    ----------
    days : float
    """

    def __init__(self, days: float):
        self.days = float(days)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        s = fb.per_object((rng.random(fb.n) * 2 - 1) * self.days).float()
        fb.points["time"] = fb.points["time"] + s[fb.owner]
        fb.time_shift = fb.time_shift + s
        return fb


class TimeCrop(Transform):
    """Keep ``days`` of each light curve, starting at a randomly chosen point.

    At least one point stays.

    Parameters
    ----------
    days : float
    """

    def __init__(self, days: float):
        self.days = float(days)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        c = fb.counts()
        pick = fb.starts() + (fb.per_object(rng.random(fb.n)).float() * c.float()).long().clamp(
            max=(c - 1).clamp(min=0)
        )
        if not len(fb.owner):
            return fb
        t0 = fb.points["time"][pick.clamp(max=len(fb.owner) - 1)]
        t = fb.points["time"]
        return fb.keep((t >= t0[fb.owner]) & (t <= t0[fb.owner] + self.days))


class AddNoise(Transform):
    """Add noise of up to ``scale`` x flux_err; flux_err grows to match.

    Each object gets a random share in [0, scale].

    Parameters
    ----------
    scale : float

    Raises
    ------
    ValueError
        When run without the flux_err column.
    """

    def __init__(self, scale: float):
        self.scale = float(scale)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        if "flux_err" not in fb.points:
            raise ValueError("AddNoise needs flux and flux_err columns")
        s = fb.per_object(rng.random(fb.n) * self.scale).float()[fb.owner]
        err = fb.points["flux_err"]
        extra = s * err
        fb.points["flux"] = (
            fb.points["flux"] + extra * fb.per_object(rng.standard_normal(len(err))).float()
        )
        fb.points["flux_err"] = torch.sqrt(err**2 + extra**2)
        return fb


class FluxScale(Transform):
    """Make each object brighter or fainter by a random amount in [-mag, mag] magnitudes.

    Breaks the redshift target (``breaks = {"redshift"}``).

    Parameters
    ----------
    mag : float
    """

    breaks = frozenset({"redshift"})

    def __init__(self, mag: float):
        self.mag = float(mag)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        f = fb.per_object(10 ** (-0.4 * (rng.random(fb.n) * 2 - 1) * self.mag)).float()
        for c in ("flux", "flux_err"):
            if c in fb.points:
                fb.points[c] = fb.points[c] * f[fb.owner]
        fb.flux_scale = fb.flux_scale * f
        return fb


def _cut_after(fb, rng, days, min_keep):
    """Pick a random cut time in ``days`` for each object.

    The cut moves later if needed so ``min_keep`` points come before it.
    """
    lo, hi = days
    cut = (
        fb.per_object(lo + rng.random(fb.n) * (hi - lo)).float() * fb.time_stretch + fb.time_shift
    )
    c = fb.counts()
    k = fb.starts() + torch.clamp(
        torch.minimum(c, torch.tensor(min_keep, device=fb.device)) - 1, min=0
    )
    if len(fb.owner):
        kth = fb.points["time"][k.clamp(max=len(fb.owner) - 1)]
        cut = torch.where(c > 0, torch.maximum(cut, kth), cut)
    return cut


class Truncate(Transform):
    """Early-time data: keep the points up to a random time after the anchor.

    Parameters
    ----------
    days : tuple of float, default (0.0, 30.0)
        The cut is at a random time in (low, high) days after the anchor; it moves later if
        needed to keep ``min_keep`` points.
    min_keep : int, default 1
    """

    def __init__(self, days: tuple[float, float] = (0.0, 30.0), min_keep: int = 1):
        self.days, self.min_keep = (float(days[0]), float(days[1])), int(min_keep)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        cut = _cut_after(fb, rng, self.days, self.min_keep)
        return fb.keep(fb.points["time"] <= cut[fb.owner])


class Interpolate(Transform):
    """Hide a random share of each object's points, to be filled in.

    Parameters
    ----------
    fraction : float, default 0.2
        Share of the points to hide.
    min_context : int, default 3
        At least this many points stay visible.
    """

    hides = True

    def __init__(self, fraction: float = 0.2, min_context: int = 3):
        self.fraction, self.min_context = float(fraction), int(min_context)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        u = fb.per_object(_uniform(rng, len(fb.owner))).float()
        return fb.hide((u < self.fraction) & ~_protect(fb, u, self.min_context))


class Forecast(Transform):
    """Hide every point after a random time, to be forecast.

    Parameters
    ----------
    days : tuple of float, default (0.0, 30.0)
        The cut is at a random time in (low, high) days after the anchor.
    min_context : int, default 3
        At least this many points stay visible.
    """

    hides = True

    def __init__(self, days: tuple[float, float] = (0.0, 30.0), min_context: int = 3):
        self.days, self.min_context = (float(days[0]), float(days[1])), int(min_context)

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        cut = _cut_after(fb, rng, self.days, self.min_context)
        return fb.hide(fb.points["time"] > cut[fb.owner])


# ----------------------------------------------------------------------------------------------
# phase 6
def _top_k(cand: torch.Tensor, k: torch.Tensor, rng) -> torch.Tensor:
    """Per row, a random ``k[row]`` of the True entries of ``cand``.

    All of them if there are fewer.
    """
    score = torch.as_tensor(rng.random(tuple(cand.shape)), device=cand.device).float()
    score = torch.where(cand, score, torch.full_like(score, -1.0))
    order = torch.argsort(score, dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(
        1, order, torch.arange(cand.shape[1], device=cand.device).expand_as(order).contiguous()
    )
    return cand & (rank < k[:, None])


def _random_choice_mask(present: torch.Tensor, n_lo: int, n_hi: int, rng) -> torch.Tensor:
    """Per row, keep a random n of the True entries.

    n is in n_lo..n_hi, at most the number present, and at least 1.
    """
    have = present.sum(1)
    lo = torch.clamp(torch.minimum(torch.full_like(have, n_lo), have), min=1)
    hi = torch.clamp(torch.minimum(torch.full_like(have, n_hi), have), min=1)
    u = torch.as_tensor(rng.random(len(have)), device=present.device).float()
    k = lo + (u * (hi - lo + 1).float()).long().clamp(max=(hi - lo))
    return _top_k(present, k, rng)


class Gaps(Transform):
    """Remove random stretches of time from each light curve, as bad weather or a season gap would.

    Points are kept if a gap would remove all of them.

    Parameters
    ----------
    n : int, default 1
        Gaps per object.
    days : tuple of float, default (5.0, 20.0)
        (low, high) length of each gap.
    """

    def __init__(self, n: int = 1, days: tuple[float, float] = (5.0, 20.0)):
        self.n, self.days = int(n), (float(days[0]), float(days[1]))

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        if not len(fb.owner):
            return fb
        t = fb.points["time"]
        lo = torch.full((fb.n,), float("inf"), device=fb.device).scatter_reduce(
            0, fb.owner, t, "amin"
        )
        hi = torch.full((fb.n,), -float("inf"), device=fb.device).scatter_reduce(
            0, fb.owner, t, "amax"
        )
        gone = torch.zeros(len(t), dtype=torch.bool, device=fb.device)
        for _ in range(self.n):
            length = fb.per_object(
                self.days[0] + rng.random(fb.n) * (self.days[1] - self.days[0])
            ).float()
            start = lo + fb.per_object(rng.random(fb.n)).float() * (hi - lo)
            gone |= (t >= start[fb.owner]) & (t < (start + length)[fb.owner])
        left = torch.bincount(fb.owner[~gone], minlength=fb.n)
        gone &= (left > 0)[fb.owner]
        return fb.keep(~gone)


class KeepBands(Transform):
    """Keep only some bands of each object.

    Objects keep at least one band they have points in.

    Parameters
    ----------
    n : tuple of int, optional
        Keep a random (low, high) number of the bands left.
    where : callable, optional
        Keep the bands where ``where(row)`` is True; ``row`` is the band-table row with survey,
        band and, from the cards, pivot_A (the band's central wavelength in Angstrom).
    """

    def __init__(
        self, n: tuple[int, int] | None = None, where: Callable[[dict], bool] | None = None
    ):
        self.n, self.where = (None if n is None else (int(n[0]), int(n[1]))), where

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        bt = fb.info["bands"]
        nb = len(bt)
        have = fb.present(fb.points["band"], nb)
        allowed = torch.ones(nb, dtype=torch.bool, device=fb.device)
        if self.where is not None:
            allowed = torch.tensor([bool(self.where(r)) for r in bt], device=fb.device)
        cand = have & allowed
        # nothing allowed: keep what there is
        cand = torch.where(cand.any(1, keepdim=True), cand, have)
        if self.n is not None:
            cand = _random_choice_mask(cand, self.n[0], self.n[1], rng)
        return fb.keep(cand[fb.owner, fb.points["band"]])


class KeepSurveys(Transform):
    """Keep only some surveys of each object.

    Objects keep at least one survey.

    Parameters
    ----------
    names : list of str, optional
        Keep these surveys.
    n : tuple of int, optional
        Keep a random (low, high) number of the surveys left.
    where : callable, optional
        Keep the surveys where ``where(card)`` is True (``card`` is the survey card, or None).
    """

    def __init__(
        self,
        names: Iterable[str] | None = None,
        n: tuple[int, int] | None = None,
        where: Callable[[object], bool] | None = None,
    ):
        self.names = None if names is None else [x.upper() for x in names]
        self.n, self.where = (None if n is None else (int(n[0]), int(n[1]))), where

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        surveys = fb.info["surveys"]
        ns = len(surveys)
        have = fb.present(fb.points["survey"], ns)
        allowed = torch.ones(ns, dtype=torch.bool, device=fb.device)
        if self.names is not None:
            allowed &= torch.tensor([s in self.names for s in surveys], device=fb.device)
        if self.where is not None:
            cards = fb.info.get("cards", {})
            allowed &= torch.tensor(
                [bool(self.where(cards.get(s))) for s in surveys], device=fb.device
            )
        cand = have & allowed
        if self.names is None and self.where is None:
            cand = have
        else:
            cand = torch.where(cand.any(1, keepdim=True), cand, have)
        if self.n is not None:
            cand = _random_choice_mask(cand, self.n[0], self.n[1], rng)
        return fb.keep(cand[fb.owner, fb.points["survey"]])


class CropDays(Transform):
    """Keep a stretch of each light curve, starting at a random point.

    At least one point stays.

    Parameters
    ----------
    days : tuple of float, default (10.0, 30.0)
        (low, high) length of the stretch.
    """

    def __init__(self, days: tuple[float, float] = (10.0, 30.0)):
        self.days = (float(days[0]), float(days[1]))

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        if not len(fb.owner):
            return fb
        c = fb.counts()
        pick = fb.starts() + (fb.per_object(rng.random(fb.n)).float() * c.float()).long().clamp(
            max=(c - 1).clamp(min=0)
        )
        t0 = fb.points["time"][pick.clamp(max=len(fb.owner) - 1)]
        span = fb.per_object(
            self.days[0] + rng.random(fb.n) * (self.days[1] - self.days[0])
        ).float()
        t = fb.points["time"]
        return fb.keep((t >= t0[fb.owner]) & (t <= (t0 + span)[fb.owner]))


class KeepPoints(Transform):
    """Keep a run of consecutive points.

    Parameters
    ----------
    n : tuple of int, default (10, 50)
        (low, high) number of points.
    """

    def __init__(self, n: tuple[int, int] = (10, 50)):
        self.n = (int(n[0]), int(n[1]))

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        c = fb.counts()
        k = torch.minimum(fb.per_object(rng.integers(self.n[0], self.n[1] + 1, fb.n)).long(), c)
        first = (fb.per_object(rng.random(fb.n)).float() * (c - k + 1).float()).long()
        r = fb.rank()
        return fb.keep((r >= first[fb.owner]) & (r < (first + k)[fb.owner]))


def _distance(z, h0=70.0, om0=0.315):
    """Luminosity distance [Mpc] in a flat Lambda-CDM universe.

    A numerical integral; z is a numpy array.
    """
    z = np.atleast_1d(np.asarray(z, float))
    grid = np.linspace(0, max(float(z.max()), 1e-6), 4001)
    inv_e = 1.0 / np.sqrt(om0 * (1 + grid) ** 3 + 1 - om0)
    dc = np.concatenate([[0], np.cumsum((inv_e[1:] + inv_e[:-1]) / 2 * np.diff(grid))])
    return (1 + z) * 299792.458 / h0 * np.interp(z, grid, dc)


class Redshift(Transform):
    """Move each object to a new redshift z' = z + dz, with dz random in [-dz_max, dz_max].

    Approximate (``approximate = True``): times from the anchor stretch by (1 + z') / (1 + z),
    and fluxes scale by the change in distance, (D_L(z) / D_L(z'))^2 (1 + z') / (1 + z). The
    spectrum is not shifted through the filters (no K-correction), and whether the survey would
    still have found the object is not checked. Fainter points get extra noise so their scatter
    matches their errors; brighter points get larger errors. The redshift and noiseless targets
    are changed to match. Needs the redshift target in the export.

    Parameters
    ----------
    dz_max : float, default 0.2
    z_min : float, default 0.01
        The new redshift is at least this.
    h0 : float, default 70.0
        Hubble constant of the flat cosmology (as the elynx default).
    om0 : float, default 0.315
        Matter density of the flat cosmology.

    Raises
    ------
    ValueError
        When run on an export without the redshift target.
    """

    approximate = True

    def __init__(
        self, dz_max: float = 0.2, z_min: float = 0.01, h0: float = 70.0, om0: float = 0.315
    ):
        self.dz_max, self.z_min, self.h0, self.om0 = (
            float(dz_max),
            float(z_min),
            float(h0),
            float(om0),
        )

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        if "redshift" not in fb.extra:
            raise ValueError(
                "Redshift needs the true redshift (export with Prepare(targets=[..., 'redshift']))"
            )
        z = fb.extra["redshift"].cpu().numpy().astype(float)
        z2 = np.maximum(z + (rng.random(fb.n) * 2 - 1) * self.dz_max, self.z_min)
        stretch = (1 + z2) / (1 + z)
        f = (_distance(z, self.h0, self.om0) / _distance(z2, self.h0, self.om0)) ** 2 * stretch
        st, ft = fb.per_object(stretch).float(), fb.per_object(f).float()
        fb.points["time"] = fb.points["time"] * st[fb.owner]
        fb.time_stretch, fb.time_shift = fb.time_stretch * st, fb.time_shift * st
        if "flux" in fb.points:
            fp = ft[fb.owner]
            flux = fb.points["flux"] * fp
            if "flux_err" in fb.points:
                err = fb.points["flux_err"]
                fainter = fp < 1
                extra = torch.sqrt(torch.clamp(1 - fp**2, min=0)) * err
                noise = fb.per_object(rng.standard_normal(len(err))).float()
                flux = torch.where(fainter, flux + extra * noise, flux)
                fb.points["flux_err"] = torch.where(fainter, err, err * fp)
            fb.points["flux"] = flux
        fb.flux_scale = fb.flux_scale * ft
        fb.extra["redshift"] = fb.per_object(z2).float()
        return fb


class MaskBlocks(Transform):
    """JEPA-style masking: hide blocks of each object's points as targets.

    The hidden points go to ``query_*``, with ``query_block`` telling the blocks apart. The
    context keeps everything else, so no target flux is in the context (unless ``overlap``).

    Parameters
    ----------
    by : {"time", "band", "survey"}, default "time"
        Blocks of time, whole bands (one per block) or whole surveys (one per block).
    n_blocks : int, default 1
    days : tuple of float, default (5.0, 20.0)
        (low, high) length of each time block.
    min_context : int, default 3
        At least this many points stay in the context (blocks are made smaller if needed).
    overlap : bool, default False
        Leave the targets in the context too.
    targets : list of str, optional
        For bands and surveys: hide these ("LSST:g" for bands, "EUCLID" for surveys). Objects
        keep at least one band (survey) as context.
    where : callable, optional
        For bands and surveys: hide those where ``where(row or card)`` is True. Default: random.

    Raises
    ------
    ValueError
        For an unknown ``by``, or ``targets`` / ``where`` with ``by="time"``.
    """

    hides = True

    def __init__(
        self,
        by: str = "time",
        n_blocks: int = 1,
        days: tuple[float, float] = (5.0, 20.0),
        min_context: int = 3,
        overlap: bool = False,
        targets: Iterable[str] | None = None,
        where: Callable[[object], bool] | None = None,
    ):
        if by not in ("time", "band", "survey"):
            raise ValueError("by must be 'time', 'band' or 'survey'")
        if by == "time" and (targets is not None or where is not None):
            raise ValueError(
                "targets and where choose bands or surveys; use by='band' or by='survey'"
            )
        self.by, self.n_blocks, self.days = by, int(n_blocks), (float(days[0]), float(days[1]))
        self.min_context, self.overlap = int(min_context), bool(overlap)
        self.targets = (
            None if targets is None else [t if by == "band" else t.upper() for t in targets]
        )
        self.where = where

    def __call__(self, fb: FlatBatch, rng: np.random.Generator) -> FlatBatch:
        npt = len(fb.owner)
        block = torch.full((npt,), -1, dtype=torch.long, device=fb.device)
        if npt == 0:
            return fb.hide(block >= 0)
        if self.by == "time":
            t = fb.points["time"]
            lo = torch.full((fb.n,), float("inf"), device=fb.device).scatter_reduce(
                0, fb.owner, t, "amin"
            )
            hi = torch.full((fb.n,), -float("inf"), device=fb.device).scatter_reduce(
                0, fb.owner, t, "amax"
            )
            for k in range(self.n_blocks):
                length = fb.per_object(
                    self.days[0] + rng.random(fb.n) * (self.days[1] - self.days[0])
                ).float()
                start = lo + fb.per_object(rng.random(fb.n)).float() * (hi - lo)
                inside = (t >= start[fb.owner]) & (t < (start + length)[fb.owner]) & (block < 0)
                block[inside] = k
        else:
            col = fb.points["band" if self.by == "band" else "survey"]
            if self.by == "band":
                names = [f"{r['survey']}:{r['band']}" for r in fb.info["bands"]]
                items = fb.info["bands"]
            else:
                names = list(fb.info["surveys"])
                items = [fb.info.get("cards", {}).get(x) for x in names]
            nv = len(names)
            allowed = np.ones(nv, bool)
            if self.targets is not None:
                allowed &= np.isin(names, self.targets)
            if self.where is not None:
                allowed &= np.array([bool(self.where(x)) for x in items], bool)
            chosen_by_rule = self.targets is not None or self.where is not None
            have = fb.present(col, nv)
            cand = have & torch.from_numpy(allowed).to(fb.device)[None, :]
            n_have = have.sum(1)
            # every allowed one, but leave at least one band (survey) as context
            if chosen_by_rule:
                n_pick = torch.minimum(cand.sum(1), n_have - 1)
            else:
                n_pick = torch.clamp(
                    torch.minimum(torch.full_like(n_have, self.n_blocks), n_have - 1), min=0
                )
            chosen = _top_k(cand, n_pick, rng)
            # number the chosen ones 0, 1, ... in each row
            num = torch.cumsum(chosen.long(), 1) - 1
            pick = torch.where(chosen, num, torch.full_like(num, -1))
            block = pick[fb.owner, col]
        # keep min_context points visible: un-hide the latest-ranked hidden points of objects with
        # too few left
        hidden = block >= 0
        u = fb.per_object(rng.random(npt)).float()
        protect = _protect(fb, torch.where(hidden, u * 0.5, 0.5 + u * 0.5), self.min_context)
        hidden &= ~protect
        fb.points["block"] = torch.where(hidden, block, torch.full_like(block, -1))
        fb.hide(hidden, keep_visible=self.overlap)
        fb.points.pop("block")
        return fb
