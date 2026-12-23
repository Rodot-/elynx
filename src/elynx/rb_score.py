"""A real/bogus score for every detection (issue #176), an option off by default.

Real alert streams give every detection a score from 0 (an artefact) to 1 (a real change in
brightness): Rubin's ``reliability`` and ZTF's ``drb``. Brokers cut on it. With the run file's
``rb_score`` section, every detection of a survey that has a real/bogus stage (LSST and ZTF)
gets a made-up score, in the PHOT column ``SIM_RB`` (NaN for points that aren't detections):

.. code-block:: yaml

    rb_score:                   # null (default): off
      cut: null                 # e.g. 0.5: detections scored below it lose their detection flag
      snr_drop: 2.0             # how much lower real detections score near the detection limit
      snr_scale: 3.0            # ... fading over this many units of S/N above the limit
      host_drop: 1.0            # how much lower real detections score on hosts brighter than them
      surveys: {}               # survey label -> {real: [mu, sigma], bogus: [mu, sigma]}

**Scores.** A score is ``1 / (1 + exp(-y))`` with ``y`` drawn from a normal distribution: one
for real detections and one for false ones (#90's ``SIM_BOGUS`` = 1). Each survey's file holds
its two distributions (``rb_score: {real: [mu, sigma], bogus: [mu, sigma]}``), fitted to
published error rates:

* **ZTF** (``drb``, Duev et al. 2019): at a cut of 0.5, 1.1% of real detections are missed and
  2.9% of false ones pass; at 0.65, 1.7% each. Real ``[8.33, 3.64]``, false ``[-5.23, 2.76]``.
* **LSST** (``reliability``, Rubin DMTN-337, model v0.3): purity and completeness both 93.1% at
  0.596 on detections labelled by volunteers, taken as 6.9% missed and 6.9% passing, with
  ``sigma = 2``. Real ``[3.36, 2.0]``, false ``[-2.58, 2.0]``. Rough: the note gives no score
  distributions.

**Near the limit and on bright hosts.** Both papers find that real detections at low S/N score
lower. A real detection's ``mu`` is lowered by ``snr_drop * exp(-(snr - limit) / snr_scale)``
(``limit``: the survey's detection S/N), and by ``host_drop * log(1 + host / flux)`` when host
noise (#31) gives the host's light under the PSF. These two shapes are made up; the published
rates above are matched far above the limit.

**The cut** (``cut``) drops a detection's flag before the trigger, as a broker that filters on
the score would see it. The score is kept, so a later cut can be applied to the data. The draws
have their own random numbers, so nothing else in a run changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULTS: dict[str, Any] = {
    "cut": None,
    "snr_drop": 2.0,
    "snr_scale": 3.0,
    "host_drop": 1.0,
    "surveys": {},
}


def settings(cfg: dict) -> dict | None:
    """The run's real/bogus score settings, with defaults filled in.

    Parameters
    ----------
    cfg : dict
        The run configuration.

    Returns
    -------
    dict or None
        None when off (no ``rb_score`` section, ``null`` or ``false``; datasets made before #176).

    Raises
    ------
    ValueError
        For unknown keys, a cut outside 0-1 or a negative number.
    """
    val = cfg.get("rb_score")
    if val is None or val is False:  # an empty section ({}) turns it on with the defaults
        return None
    val = {} if val is True else dict(val)
    unknown = set(val) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"rb_score: unknown settings {sorted(unknown)}")
    out = {**DEFAULTS, **val}
    if out["cut"] is not None:
        out["cut"] = float(out["cut"])
        if not 0.0 <= out["cut"] <= 1.0:
            raise ValueError("rb_score.cut must be between 0 and 1")
    for k in ("snr_drop", "host_drop"):
        out[k] = float(out[k])
        if out[k] < 0:
            raise ValueError(f"rb_score.{k} must be >= 0")
    out["snr_scale"] = float(out["snr_scale"])
    if out["snr_scale"] <= 0:
        raise ValueError("rb_score.snr_scale must be > 0")
    out["surveys"] = {str(k): dict(v) for k, v in (out["surveys"] or {}).items()}
    return out


def _pair(v: Any, what: str) -> tuple[float, float]:
    mu, sigma = (float(x) for x in v)
    if sigma <= 0:
        raise ValueError(f"rb_score: {what} sigma must be > 0")
    return mu, sigma


@dataclass
class RBScore:
    """Real/bogus scores of one survey.

    Attributes
    ----------
    real, bogus : tuple of float
        ``(mu, sigma)`` of the normal distribution whose logistic is the score.
    cut : float or None
        Detections scored below it lose their detection flag.
    snr_drop, snr_scale, host_drop : float
        See the module notes.
    """

    real: tuple[float, float]
    bogus: tuple[float, float]
    cut: float | None = None
    snr_drop: float = 2.0
    snr_scale: float = 3.0
    host_drop: float = 1.0

    @classmethod
    def for_survey(cls, run: dict, label: str, survey_cfg: dict) -> RBScore | None:
        """The survey's scores, or None when it has no real/bogus stage.

        Parameters
        ----------
        run : dict
            Output of :func:`settings`.
        label : str
            The survey's label; the run file's ``surveys`` is keyed by it.
        survey_cfg : dict
            The survey's configuration (its ``rb_score`` section is the default).

        Returns
        -------
        RBScore or None
        """
        own = dict(survey_cfg.get("rb_score") or {})
        own.update(run["surveys"].get(label) or {})
        if not own.get("real") or not own.get("bogus"):
            return None
        return cls(
            _pair(own["real"], "real"),
            _pair(own["bogus"], "bogus"),
            run["cut"],
            run["snr_drop"],
            run["snr_scale"],
            run["host_drop"],
        )

    def draw(
        self,
        det: np.ndarray,
        snr: np.ndarray,
        snr_min: float,
        rng: np.random.Generator,
        false_only: np.ndarray | None = None,
        host_ratio: np.ndarray | None = None,
    ) -> np.ndarray:
        """A score for each detection (NaN for the other points).

        Parameters
        ----------
        det : numpy.ndarray of bool
            Which points are detections.
        snr : numpy.ndarray
            Each point's measured S/N.
        snr_min : float
            The survey's detection limit (S/N).
        rng : numpy.random.Generator
            Their own random numbers.
        false_only : numpy.ndarray of bool, optional
            Points detected only because of a false detection (#90): scored as false.
        host_ratio : numpy.ndarray, optional
            Host light under the PSF / the point's flux (None: no host term).

        Returns
        -------
        numpy.ndarray
        """
        det = np.asarray(det, bool)
        n = len(det)
        g = rng.standard_normal(n)  # the same numbers whatever the detections
        snr = np.nan_to_num(np.asarray(snr, float), nan=0.0)
        mu = self.real[0] - self.snr_drop * np.exp(
            -np.clip(snr - snr_min, 0.0, None) / self.snr_scale
        )
        if host_ratio is not None and self.host_drop > 0:
            h = np.clip(np.nan_to_num(np.asarray(host_ratio, float), nan=0.0), 0.0, None)
            mu = mu - self.host_drop * np.log1p(h)
        y = mu + self.real[1] * g
        if false_only is not None:
            f = np.asarray(false_only, bool)
            y = np.where(f, self.bogus[0] + self.bogus[1] * g, y)
        with np.errstate(over="ignore"):
            score = 1.0 / (1.0 + np.exp(-y))
        return np.where(det, score, np.nan)
