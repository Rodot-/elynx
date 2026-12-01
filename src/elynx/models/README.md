# src/elynx/models
- `templates.py`: SNANA SIMSED / NON1ASED parsing + caching, `ScaledTemplateModel` (LightCurveLynx SED template model with magnitude offsets).
- `factory.py`: `build_model(class_cfg)` -> `ModelSpec` (model + population sampler); SALT3, SIMSED and NON1A builders; dust effects; host A_V laws.
