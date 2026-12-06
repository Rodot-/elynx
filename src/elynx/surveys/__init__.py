"""Survey builders.  ``build_survey(name, cfg)`` returns a :class:`SurveySetup`."""

from __future__ import annotations

from elynx.surveys.base import MaglimObsTable, SurveySetup  # noqa: F401

_BUILDERS = {}


def _register():
    from elynx.surveys.custom import build_custom
    from elynx.surveys.decam import build_decam
    from elynx.surveys.euclid import build_euclid
    from elynx.surveys.jwst import build_jwst, build_truth_bands
    from elynx.surveys.ps1 import build_ps1
    from elynx.surveys.roman import build_roman
    from elynx.surveys.rubin import build_rubin
    from elynx.surveys.ztf import build_ztf

    _BUILDERS.update(
        {
            "rubin": build_rubin,
            "ztf": build_ztf,
            "ps1": build_ps1,
            "roman": build_roman,
            "euclid": build_euclid,
            "decam": build_decam,
            "jwst": build_jwst,
            "truth": build_truth_bands,
            "custom": build_custom,
        }
    )


def build_survey(name: str, cfg: dict | None = None) -> SurveySetup:
    """Build a survey by its configuration name.

    Parameters
    ----------
    name : str
        ``rubin``, ``ztf``, ``ps1``, ``roman``, ``euclid``, ``jwst``, ``decam``, a
        truth-only band set, a made-up survey (e.g. ``madeup/set1/MU001``, a file in
        ``configs/surveys``), or the path of a survey YAML file.
    cfg : dict, optional
        Overrides of the survey configuration.

    Returns
    -------
    SurveySetup
    """
    from elynx.config import deep_merge, load_survey_config

    if not _BUILDERS:
        _register()
    base = load_survey_config(name)
    cfg = deep_merge(base, cfg or {})
    builder = _BUILDERS[cfg.get("builder", name)]
    return builder(cfg)
