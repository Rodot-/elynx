# Progress notes (Claude working log)

See PLAN.md for the approved plan.  This file records decisions, substitutions and status.

## Environment
- conda env at `./env` (python 3.12, lightcurvelynx 0.8.1 from conda-forge). `environment.yml` in repo.
- Library caches redirected into `data/cache` (set in `src/elynx/__init__.py` + conda env vars).
- Resource caps: jobs <= 16 (MAX_JOBS in pipeline.py).

## Data sources (all public)
| Item | Source | Notes |
|---|---|---|
| Rubin cadence | OpSim baseline_v5.3.7_10yrs.db (s3df.slac.stanford.edu) | 1.81M visits, MJD 61208-64860 |
| ZTF cadence | IRSA TAP ztf.ztf_current_meta_sci aggregated per exposure | 2019-01-01..2022-01-01; scripts/fetch_ztf_obslog.py |
| PS1 cadence | **synthetic** (PS1 DR2 TAP has no frame-level MJDs) | Chambers+2016 stats; 3pi default, MDS optional |
| Roman cadence | **synthetic** HLTDS (Rose+2021 reference), location free | noise: LightCurveLynx Roman model |
| SED libraries | PLAsTiCC Zenodo 2612896 | SIMSED + NON1ASED |
| V19 templates, KN-B19 | SNDATA_ROOT Zenodo 23934400 (2026-11-03) | pending check |
| Hosts | COSMOS2020 Classic via IRSA TAP (580k gals, z<4.6) | substitute for NERSC cosmoDC2 HOSTLIB |
| Photo-z | LSST_photoz_G18.HOSTLIB (PLAsTiCC Zenodo) | Graham+2018 |
| MW dust | SFD98 (github kbarbary/sfddata mirror; Harvard dataverse 403'd) | x0.86 |
| ELAsTiCC2 settings | public READMEs in data/derived/elasticc2_readmes | gentypes, NON1A offsets, AV laws |

## Fixed issues
- MOSFiT SIMSED fluxes overflow float32 -> FLUX_SCALE applied before caching.
- SALT3 beyond +50 d -> LinearDecayOnMag(0.025 mag/day) late-time extrapolation (ELAsTiCC used 2-exp model).
- CCM89/F99 out-of-range wavelengths at high z -> ClippedExtinctionEffect.
- Roman passband URL in lightcurvelynx 0.8.1 is stale -> file placed manually in data/passbands/Roman.

## Status
- [x] env, git, skeleton
- [x] surveys (rubin, ps1, roman); ztf awaiting log download
- [x] models: SALT3, SIMSED, NON1A; class configs for 14 classes
- [x] simulate driver, io writers, zmax, pipeline, CLI, plotting
- [x] unit tests (17 passing)
- [ ] V19 (+HostXT) classes and KN_B19 from SNDATA_ROOT
- [ ] docs (Sphinx), READMEs
- [ ] 100/class test run -> report to user (checkpoint)
- [ ] final 10k run (after user OK)
