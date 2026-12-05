"""Changes to the points of a batch, made while it is built: augmentations, early-time cuts, and hiding points for
interpolation and forecasting targets.

Pass a list to ``make_loader(..., transforms=[...])``; they run in that order, on the CPU or the GPU, before the
batch is padded. They are seeded by (seed, epoch, batch), so the same seed gives the same batches.

Augmentations (training only)::

    PointDropout(p)          leave out each point with chance p (at least ``min_keep`` points stay)
    TimeShift(days)          add the same random shift in [-days, days] to every time of an object
    TimeCrop(days)           keep ``days`` of the light curve, starting at a random point
    AddNoise(scale)          add noise of up to ``scale`` x flux_err; flux_err grows to match
    FluxScale(mag)           make an object brighter or fainter by up to ``mag`` magnitudes

Early-time data::

    Truncate(days)           keep only points up to a random time in ``days`` = (low, high) after the anchor

Targets that hide points (at most one per loader). The hidden points go to ``query_*`` keys of the batch
(``query_time``, ``query_band``, ``query_flux``, ..., ``query_mask``) and are not in the inputs::

    Interpolate(fraction)    hide a random share of the points
    Forecast(days)           hide every point after a random time in ``days`` = (low, high) after the anchor

Each transform lists the targets it makes untrue in ``breaks``: ``FluxScale`` changes the brightness, so the
redshift no longer matches it. A loader refuses such a pair unless ``allow_broken_targets=True``. ``TimeShift``
and ``FluxScale`` are applied to the ``noiseless`` target as well, so it stays true.

Your own transform: a class with ``__call__(self, fb, rng)`` that changes ``fb`` (a ``FlatBatch``) and returns
it. Use only torch operations on its tensors, and ``rng`` (a numpy Generator) for random numbers.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch


@dataclasses.dataclass
class FlatBatch:
    """The points of a batch end to end, before padding.

    ``points``: column -> tensor [N]; ``owner``: object row of each point [N]; ``n``: number of objects.
    ``query``/``query_owner``: hidden points (for interpolation and forecasting), or None.
    ``time_shift``, ``flux_scale``: per object [n], what was done to the times and fluxes."""

    points: dict
    owner: torch.Tensor
    n: int
    time_shift: torch.Tensor
    flux_scale: torch.Tensor
    query: dict | None = None
    query_owner: torch.Tensor | None = None

    @property
    def device(self):
        return self.owner.device

    def counts(self) -> torch.Tensor:
        return torch.bincount(self.owner, minlength=self.n)

    def starts(self) -> torch.Tensor:
        """Index of each object's first point (points of one object are together, in time order)."""
        c = self.counts()
        return torch.cumsum(c, 0) - c

    def rank(self) -> torch.Tensor:
        """Position of each point within its object (0, 1, 2, ...)."""
        return torch.arange(len(self.owner), device=self.device) - self.starts()[self.owner]

    def per_object(self, values) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values), device=self.device)

    def keep(self, keep: torch.Tensor) -> FlatBatch:
        """Keep only the points where ``keep`` is True."""
        self.points = {c: v[keep] for c, v in self.points.items()}
        self.owner = self.owner[keep]
        return self

    def hide(self, hide: torch.Tensor) -> FlatBatch:
        """Move the points where ``hide`` is True to ``query``."""
        if self.query is not None:
            raise ValueError("only one transform can hide points (Interpolate or Forecast)")
        self.query = {c: v[hide] for c, v in self.points.items()}
        self.query_owner = self.owner[hide]
        return self.keep(~hide)


def _protect(fb: FlatBatch, score: torch.Tensor, n_keep: int) -> torch.Tensor:
    """True for the ``n_keep`` points of each object with the highest ``score``."""
    if n_keep <= 0 or not len(score):
        return torch.zeros_like(score, dtype=torch.bool)
    key = fb.owner.double() * 4.0 - score.double()  # by object, then highest score first (score in [0, 1))
    order = torch.argsort(key)
    pos = torch.empty_like(order)
    pos[order] = torch.arange(len(order), device=fb.device)
    return (pos - fb.starts()[fb.owner]) < n_keep


def _uniform(rng, n, size=None) -> np.ndarray:
    return rng.random(n if size is None else (n, size))


class Transform:
    breaks: frozenset = frozenset()
    hides = False

    def __call__(self, fb: FlatBatch, rng) -> FlatBatch:
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={v}' for k, v in vars(self).items())})"


class PointDropout(Transform):
    def __init__(self, p: float, min_keep: int = 1):
        self.p, self.min_keep = float(p), int(min_keep)

    def __call__(self, fb, rng):
        u = fb.per_object(_uniform(rng, len(fb.owner))).float()
        return fb.keep((u >= self.p) | _protect(fb, u, self.min_keep))


class TimeShift(Transform):
    def __init__(self, days: float):
        self.days = float(days)

    def __call__(self, fb, rng):
        s = fb.per_object((rng.random(fb.n) * 2 - 1) * self.days).float()
        fb.points["time"] = fb.points["time"] + s[fb.owner]
        fb.time_shift = fb.time_shift + s
        return fb


class TimeCrop(Transform):
    """Keep ``days`` of each light curve, starting at a randomly chosen point (so at least one point stays)."""

    def __init__(self, days: float):
        self.days = float(days)

    def __call__(self, fb, rng):
        c = fb.counts()
        pick = fb.starts() + (fb.per_object(rng.random(fb.n)).float() * c.float()).long().clamp(max=(c - 1).clamp(min=0))
        if not len(fb.owner):
            return fb
        t0 = fb.points["time"][pick.clamp(max=len(fb.owner) - 1)]
        t = fb.points["time"]
        return fb.keep((t >= t0[fb.owner]) & (t <= t0[fb.owner] + self.days))


class AddNoise(Transform):
    def __init__(self, scale: float):
        self.scale = float(scale)

    def __call__(self, fb, rng):
        if "flux_err" not in fb.points:
            raise ValueError("AddNoise needs flux and flux_err columns")
        s = fb.per_object(rng.random(fb.n) * self.scale).float()[fb.owner]
        err = fb.points["flux_err"]
        extra = s * err
        fb.points["flux"] = fb.points["flux"] + extra * fb.per_object(rng.standard_normal(len(err))).float()
        fb.points["flux_err"] = torch.sqrt(err**2 + extra**2)
        return fb


class FluxScale(Transform):
    breaks = frozenset({"redshift"})

    def __init__(self, mag: float):
        self.mag = float(mag)

    def __call__(self, fb, rng):
        f = fb.per_object(10 ** (-0.4 * (rng.random(fb.n) * 2 - 1) * self.mag)).float()
        for c in ("flux", "flux_err"):
            if c in fb.points:
                fb.points[c] = fb.points[c] * f[fb.owner]
        fb.flux_scale = fb.flux_scale * f
        return fb


def _cut_after(fb, rng, days, min_keep):
    """Per object: a random cut time in ``days``, moved later if needed so ``min_keep`` points come before it."""
    lo, hi = days
    cut = fb.per_object(lo + rng.random(fb.n) * (hi - lo)).float() + fb.time_shift
    c = fb.counts()
    k = (fb.starts() + torch.clamp(torch.minimum(c, torch.tensor(min_keep, device=fb.device)) - 1, min=0))
    if len(fb.owner):
        kth = fb.points["time"][k.clamp(max=len(fb.owner) - 1)]
        cut = torch.where(c > 0, torch.maximum(cut, kth), cut)
    return cut


class Truncate(Transform):
    """Early-time data: keep the points up to a random time in ``days`` after the anchor (at least ``min_keep``)."""

    def __init__(self, days=(0.0, 30.0), min_keep: int = 1):
        self.days, self.min_keep = (float(days[0]), float(days[1])), int(min_keep)

    def __call__(self, fb, rng):
        cut = _cut_after(fb, rng, self.days, self.min_keep)
        return fb.keep(fb.points["time"] <= cut[fb.owner])


class Interpolate(Transform):
    """Hide a random ``fraction`` of each object's points (at least ``min_context`` stay visible)."""

    hides = True

    def __init__(self, fraction: float = 0.2, min_context: int = 3):
        self.fraction, self.min_context = float(fraction), int(min_context)

    def __call__(self, fb, rng):
        u = fb.per_object(_uniform(rng, len(fb.owner))).float()
        return fb.hide((u < self.fraction) & ~_protect(fb, u, self.min_context))


class Forecast(Transform):
    """Hide every point after a random time in ``days`` after the anchor (at least ``min_context`` stay visible)."""

    hides = True

    def __init__(self, days=(0.0, 30.0), min_context: int = 3):
        self.days, self.min_context = (float(days[0]), float(days[1])), int(min_context)

    def __call__(self, fb, rng):
        cut = _cut_after(fb, rng, self.days, self.min_context)
        return fb.hide(fb.points["time"] > cut[fb.owner])
