"""Survey builders.  ``build_survey(name, cfg)`` returns a :class:`SurveySetup`."""

from __future__ import annotations

from elynx.surveys.base import MaglimObsTable, SurveySetup  # noqa: F401

_BUILDERS = {}


def _register():
    from elynx.surveys.ps1 import build_ps1
    from elynx.surveys.roman import build_roman
    from elynx.surveys.rubin import build_rubin
    from elynx.surveys.ztf import build_ztf

    _BUILDERS.update({"rubin": build_rubin, "ztf": build_ztf, "ps1": build_ps1, "roman": build_roman})


def build_survey(name: str, cfg: dict | None = None) -> SurveySetup:
    """Build a survey by its config name (``rubin``, ``ztf``, ``ps1``, ``roman``)."""
    from elynx.config import deep_merge, load_survey_config

    if not _BUILDERS:
        _register()
    base = load_survey_config(name)
    cfg = deep_merge(base, cfg or {})
    builder = _BUILDERS[cfg.get("builder", name)]
    return builder(cfg)
