# src/elynx/models
- `templates.py`: SNANA SIMSED / NON1ASED parsing + caching, `library_from_sncosmo` (sncosmo TimeSeriesSources as a template library), `ScaledTemplateModel` (LightCurveLynx SED template model with magnitude offsets).
- `factory.py`: `build_model(class_cfg)` -> `ModelSpec` (model + population sampler + `flux`); builders: salt3/salt2, simsed, non1a, sncosmo_templates, redback, bayesn (with a cached, vectorised spline); strong-lensing wrapper; dust effects; host A_V laws.
- `redback_lib.py`: template libraries computed with redback models (`kind: redback`; seeded, cached).
