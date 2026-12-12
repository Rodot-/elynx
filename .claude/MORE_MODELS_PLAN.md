# Plan: more models (issue #32)

Status: plan only (2026-12-12), waiting for the user's answers in the PR.

## What sncosmo offers (checked 2026-12-12, sncosmo registry)
- s11 (Sako et al. 2011): 8 TimeSeriesSource templates (4 II, 3 Ib, 1 Ic). Works with the existing
  `sncosmo_templates` builder: a class file listing the sources is enough.
- v19 (Vincenzi et al. 2019): 132 sources (66 templates, raw and host-extinction corrected). These are the same
  templates our four `+HostXT_V19` classes already read from SNANA's files, so adding them would duplicate.
- SNEMO (snemo2 / snemo7 / snemo15, Saunders et al. 2018) and SUGAR (Leget et al. 2020): SN Ia models with free
  parameters; each needs a distribution per parameter, best taken from the published fits to their training samples.
- Not in the issue: salt3-nir (SALT3 extended to 2 micron, Pierel et al. 2022): useful for Roman, Euclid and JWST.

## Steps (proposal; one PR each)
1. sncosmo variants: s11 (one class per type, or added to the existing template classes), SNEMO and SUGAR SN Ia
   variant classes, optionally salt3-nir. Small downloads through sncosmo into $ELYNX_DATA_DIR/cache/sncosmo.
2. Infrared flag: today a band is dropped when the model covers less than `min_cov` of it at the object's redshift.
   Option: keep such bands with the SED extended (e.g. a blackbody / Rayleigh-Jeans tail matched at the model's edge)
   and flag those points in PHOT. Off by default; existing datasets unchanged.
3. Literature classes: SNe Ia-CSM, 03fg-like (super-Chandra) SNe Ia, luminous red novae, ILRTs, SLSNe II, kilonovae
   with the viewing angle tied to a gravitational-wave detection. Each needs a model source (templates, redback,
   or a parametric model) and a rate.
4. Wrappers: MOSFiT (LightCurveLynx wrapper) to make models on the fly; microlensing (PyLIMA, BAGLE,
   VBMicrolensing). New packages, conda-forge where possible; Galactic microlensing also needs a Galactic stellar
   population for positions and rates.
