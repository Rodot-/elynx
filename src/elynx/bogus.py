"""False (bogus) detections (issue #90), an option off by default.

Real difference-imaging pipelines report detections that are not real changes in brightness:
badly subtracted stars and galaxies, cosmic rays, bad pixels. With the run file's ``bogus``
section, each visit of a survey has a small chance that such a detection lands on the object:

.. code-block:: yaml

    bogus:                      # null (default): off
      density_per_deg2: {}      # survey label -> per visit per deg^2 (else the survey's own)
      radius_arcsec: 1.0        # a detection this close is linked to the object
      host_factor: 0.0          # more on bright hosts (0: spread evenly on the sky)
      snr_slope: 3.0            # N(> S/N) ~ S/N^-slope above the detection limit
      snr_max: 100.0
      count_for_trigger: false  # false: false detections never set off the trigger

Each survey's own default density is in its configuration file
(``bogus: {density_per_deg2: ...}``): LSST 450 per deg^2 per visit (the design value, Jones et
al. 2018), ZTF 160 (Masci 2017; Duev et al. 2019); other surveys have none unless set.

**Chance per visit:** ``density * pi * radius^2 * (1 + host_factor * host_snr)``, where
``host_snr`` is the host's light under the PSF divided by the point's flux error (host noise,
issue #31; 0 without it). LSST's 450 per deg^2 gives about 1 in 9,000 visits.

**Flux:** a false detection's S/N is drawn above the survey's detection limit, most near it
(N(> S/N) ~ S/N^-slope, up to ``snr_max``), and that S/N times the point's error is added to
``FLUXCAL`` (as forced photometry would measure). The point gets the normal detection bit, plus
``SIM_BOGUS`` in PHOT (1: detected only because of it; 2: it landed on a point detected anyway;
only 1 is left out of the trigger) and ``SIM_NBOGUS_<SURVEY>`` (both kinds) in HEAD. The
draws have their own random numbers, so nothing else in a run changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULTS: dict[str, Any] = {
    "density_per_deg2": {},
    "radius_arcsec": 1.0,
    "host_factor": 0.0,
    "snr_slope": 3.0,
    "snr_max": 100.0,
    "count_for_trigger": False,
}


def settings(cfg: dict) -> dict | None:
    """The run's bogus-detection settings, with defaults filled in.

    Parameters
    ----------
    cfg : dict
        The run configuration.

    Returns
    -------
    dict or None
        None when off (no ``bogus`` section, ``null`` or ``false``; datasets made before #90).

    Raises
    ------
    ValueError
        For unknown keys or a negative number.
    """
    val = cfg.get("bogus")
    if val is None or val is False:  # an empty section ({}) turns it on with the defaults
        return None
    val = {} if val is True else dict(val)
    unknown = set(val) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"bogus: unknown settings {sorted(unknown)}")
    out = {**DEFAULTS, **val}
    dens = out["density_per_deg2"] or {}
    out["density_per_deg2"] = {str(k): float(v) for k, v in dens.items()}
    for k in ("radius_arcsec", "host_factor", "snr_max"):
        out[k] = float(out[k])
        if out[k] < 0:
            raise ValueError(f"bogus.{k} must be >= 0")
    out["snr_slope"] = float(out["snr_slope"])
    if out["snr_slope"] <= 0:
        raise ValueError("bogus.snr_slope must be > 0")
    out["count_for_trigger"] = bool(out["count_for_trigger"])
    return out


@dataclass
class BogusDetections:
    """False detections of one survey.

    Attributes
    ----------
    density_per_deg2 : float
        False detections per visit per square degree.
    radius_arcsec : float
        Link radius: a false detection this close lands on the object.
    host_factor : float
        Extra chance per unit of host S/N under the PSF.
    snr_slope, snr_max : float
        S/N distribution above the detection limit.
    """

    density_per_deg2: float
    radius_arcsec: float = 1.0
    host_factor: float = 0.0
    snr_slope: float = 3.0
    snr_max: float = 100.0

    @classmethod
    def for_survey(cls, run: dict, label: str, survey_cfg: dict) -> BogusDetections | None:
        """The survey's false detections, or None when its density is 0.

        Parameters
        ----------
        run : dict
            Output of :func:`settings`.
        label : str
            The survey's label (``LSST``, ``ZTF``, ...); the run file's ``density_per_deg2`` is
            keyed by it.
        survey_cfg : dict
            The survey's configuration (its ``bogus.density_per_deg2`` is the default).

        Returns
        -------
        BogusDetections or None
        """
        dens = run["density_per_deg2"].get(label)
        if dens is None:
            dens = float(((survey_cfg.get("bogus") or {}).get("density_per_deg2")) or 0.0)
        if dens <= 0:
            return None
        return cls(
            float(dens), run["radius_arcsec"], run["host_factor"], run["snr_slope"], run["snr_max"]
        )

    def chance(self, host_snr: np.ndarray | None = None, n: int = 1) -> np.ndarray:
        """Chance of a false detection on the object at each visit.

        Parameters
        ----------
        host_snr : numpy.ndarray, optional
            Host light under the PSF / flux error, per visit (None: no host term).
        n : int
            Number of visits (used when ``host_snr`` is None).

        Returns
        -------
        numpy.ndarray
        """
        area = np.pi * (self.radius_arcsec / 3600.0) ** 2  # deg^2
        p = np.full(n if host_snr is None else len(host_snr), self.density_per_deg2 * area)
        if host_snr is not None and self.host_factor > 0:
            p = p * (1.0 + self.host_factor * np.clip(np.nan_to_num(host_snr), 0.0, None))
        return np.clip(p, 0.0, 1.0)

    def draw(
        self,
        err: np.ndarray,
        snr_min: float,
        rng: np.random.Generator,
        host_snr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Which visits get a false detection, and the flux it adds.

        Parameters
        ----------
        err : numpy.ndarray
            Flux error of each visit (any flux unit).
        snr_min : float
            The survey's detection limit (S/N).
        rng : numpy.random.Generator
            Their own random numbers.
        host_snr : numpy.ndarray, optional
            See :meth:`chance`.

        Returns
        -------
        hit : numpy.ndarray of bool
        flux : numpy.ndarray
            Added flux (0 where there is none), in the unit of ``err``.
        """
        err = np.asarray(err, float)
        n = len(err)
        hit = rng.random(n) < self.chance(host_snr, n)
        u = 1.0 - rng.random(n)  # (0, 1]: the same numbers whatever the hits
        snr = np.minimum(snr_min * u ** (-1.0 / self.snr_slope), max(self.snr_max, snr_min))
        return hit, np.where(hit, snr * np.where(np.isfinite(err), err, 0.0), 0.0)
