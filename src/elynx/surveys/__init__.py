"""Survey builders.  ``build_survey(name, cfg)`` returns a :class:`SurveySetup`."""

from __future__ import annotations

from collections.abc import Callable

from elynx.surveys.base import MaglimObsTable, SurveySetup  # noqa: F401

_BUILDERS: dict[str, Callable[[dict], SurveySetup]] = {}


def _register() -> None:
    from elynx.surveys.atlas import build_atlas
    from elynx.surveys.blackgem import build_blackgem
    from elynx.surveys.custom import build_custom
    from elynx.surveys.decam import build_decam
    from elynx.surveys.euclid import build_euclid
    from elynx.surveys.jwst import build_jwst, build_truth_bands
    from elynx.surveys.ps1 import build_ps1
    from elynx.surveys.roman import build_roman
    from elynx.surveys.rubin import build_rubin
    from elynx.surveys.rubin_too import build_rubin_too
    from elynx.surveys.skymapper import build_skymapper
    from elynx.surveys.swift import build_swift
    from elynx.surveys.ztf import build_ztf

    _BUILDERS.update(
        {
            "rubin": build_rubin,
            "rubin_too": build_rubin_too,
            "ztf": build_ztf,
            "ps1": build_ps1,
            "roman": build_roman,
            "euclid": build_euclid,
            "decam": build_decam,
            "jwst": build_jwst,
            "swift": build_swift,
            "atlas": build_atlas,
            "blackgem": build_blackgem,
            "skymapper": build_skymapper,
            "truth": build_truth_bands,
            "custom": build_custom,
        }
    )


def build_survey(name: str, cfg: dict | None = None) -> SurveySetup:
    """Build a survey by its configuration name.

    Parameters
    ----------
    name : str
        ``rubin``, ``ztf``, ``ps1``, ``roman``, ``euclid``, ``jwst``, ``decam``, ``swift``,
        ``atlas``, ``blackgem``, ``skymapper``, ``rubin_too``, a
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
    # run-file atmosphere_per_visit: every made-up ground survey with an atmosphere (#57)
    if cfg.pop("_atmosphere_per_visit", False) and isinstance(cfg.get("atmosphere"), dict):
        cfg["atmosphere"] = {**cfg["atmosphere"], "per_visit": True}
    # run-file atmosphere_per_visit_real: real surveys with a visit_atmosphere section (#172)
    if cfg.pop("_atmosphere_per_visit_real", False) and isinstance(
        cfg.get("visit_atmosphere"), dict
    ):
        cfg["visit_atmosphere"] = {**cfg["visit_atmosphere"], "per_visit": True}
    run_bogus = cfg.pop("_bogus", None)  # the run file's bogus section (#90)
    run_rb = cfg.pop("_rb_score", None)  # the run file's rb_score section (#176)
    builder = _BUILDERS[cfg.get("builder", name)]
    setup = builder(cfg)
    setup.plain_text_columns()
    if setup.visit_atmosphere is None and isinstance(cfg.get("visit_atmosphere"), dict):
        from elynx.visit_atmosphere import build_real

        setup.visit_atmosphere = build_real(cfg, setup)
    if cfg.get("detection"):
        from elynx import DATA_DIR
        from elynx.detection import DetectionEfficiency

        setup.detection = DetectionEfficiency.from_cfg(cfg["detection"], DATA_DIR)
    if run_bogus:
        from elynx.bogus import BogusDetections

        setup.bogus = BogusDetections.for_survey(run_bogus, setup.name, cfg)
    if run_rb:
        from elynx.rb_score import RBScore

        setup.rb_score = RBScore.for_survey(run_rb, setup.name, cfg)
    return wrap_noise_model(setup, cfg)


def wrap_noise_model(setup: SurveySetup, cfg: dict) -> SurveySetup:
    """Swap in the noise model the survey configuration asks for.

    ``noise_model: poisson`` (the default) keeps the builder's own model.
    ``noise_model: uncle_val`` wraps it in LightCurveLynx's ``UncleValCorrectedNoiseModel``: a
    model trained on real Rubin (Data Preview 2) measurements that scales each flux error by
    the factor ``u`` by which the real scatter differs from the simple error (``u`` is about 1
    for faint sources and up to about 2.7 for very bright ones). Settings go in an
    ``uncle_val`` section: ``model_path`` (relative to ``data/``; default: the Rubin DP2 model,
    downloaded once), ``feature_defaults``, ``input_col_map`` and ``store_uncorrected`` (also
    write the simple error as ``SIM_FLUXCALERR_UNCORR``).

    Parameters
    ----------
    setup : SurveySetup
        The survey as its builder made it.
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
        The same object, with ``noise_model`` replaced when asked.

    Raises
    ------
    ValueError
        For an unknown ``noise_model``, or the default Rubin model on a survey that isn't LSST
        (give ``uncle_val.model_path`` for other surveys).
    """
    kind = cfg.get("noise_model", "poisson")
    if kind == "poisson":
        return setup
    if kind != "uncle_val":
        raise ValueError(f"unknown noise_model '{kind}' (use 'poisson' or 'uncle_val')")
    from lightcurvelynx.noise_models.uncle_val_noise_model import UncleValCorrectedNoiseModel

    from elynx import DATA_DIR

    uv = dict(cfg.get("uncle_val") or {})
    model_path = uv.get("model_path")
    if model_path is None and not str(setup.name).upper().startswith("LSST"):
        raise ValueError(
            f"{setup.name}: the default uncle-val model was trained on Rubin (LSST) data. Give "
            "uncle_val.model_path for a model trained on this survey."
        )
    setup.noise_model = UncleValCorrectedNoiseModel(
        setup.noise_model,
        model_path=None if model_path is None else DATA_DIR / model_path,
        feature_defaults=uv.get("feature_defaults"),
        input_col_map=uv.get("input_col_map"),
        output_uncorrected_err=bool(uv.get("store_uncorrected", False)),
    )
    setup.noise_model.check_compatibility(setup.obstable, fail_on_incompatible=True)
    setup.meta["noise_model"] = f"uncle_val:{setup.noise_model.model_path.parent.name}"
    return setup
