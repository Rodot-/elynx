# Simulation method

For each class the pipeline (`elynx.pipeline.generate`) does:

1. **Detectability limit.**  `elynx.zmax.estimate_zmax` draws `zmax_samples` objects of the class
   (no dust) at a grid of redshifts, computes their noiseless peak magnitude in every filter of
   every *trigger* survey (see step 5), and takes the brightest `zmax_bright_quantile` (1%).  The class is detectable at
   z if that bright tail is brighter than a filter's deep (95th percentile) single-epoch 5-sigma
   depth plus `zmax_margin_mag` (0.5 mag).  Depths come from each survey's own noise model.  The
   largest detectable z (grid + bisection) is cached in `data/derived/zmax_table.json`.
0. **Class sizes.**  In `rate` mode a pilot run per class measures the trigger efficiency and
   `n_total` is split by the expected observed yields (see {doc}`rates`).
2. **Population.**  Per object: position (joint footprint), z from the class's rate distribution
   `R(z)/(1+z) dV/dz` (or uniform) on [z_min, min(4, z_max)],
   luminosity distance (flat LCDM, H0=70, Om=0.315), t0 in the reference survey, per-survey time
   shifts and Roman tier, Milky Way E(B-V) (SFD x 0.86), and the class parameters (template,
   magnitude offset, SALT3 x1/c/x0, host A_V, ...).  All are passed to the LightCurveLynx model as
   fixed graph parameters.
   With `peculiar_velocity: {sigma: 300}` (km/s; off by default, on in the training run file as in
   ELAsTiCC) each object also gets a line-of-sight velocity v from a Gaussian. The light is then
   redshifted by the observed redshift z_obs = (1 + z)(1 + v/c) − 1, and the luminosity distance becomes
   d_L(z) (1 + z_obs) / (1 + z) ({ref}`Davis et al. 2011 <ref-davis2011>`), so a 300 km/s velocity moves a
   z = 0.01 object by 0.001 in redshift and about 0.002 mag. The velocities have their own random numbers.
   `SIM_REDSHIFT_CMB` stays the cosmological redshift, `SIM_VPEC` holds v, and `VPEC` stays 0 (no
   correction is given, as ELAsTiCC's `VPEC_ERR: 300`). `elynx add-survey` uses the same z_obs.
   With `weak_lensing: {map: PLANCKCOSMO}` (off by default; on in the training run file) light from far
   away is also slightly magnified or demagnified by matter along the way. Each object gets a magnitude
   shift `SIM_LENSDMU` = −2.5 log10(magnification) drawn from SNANA's probability map at its redshift
   ({ref}`Shah et al. 2025 <ref-shah2025>`, {ref}`Kainulainen & Marra 2011 <ref-kainulainen2011>`; z 0.1–3.0).
   `map: MICECAT` uses ELAsTiCC's older, coarser map instead (z 0.4–3.9), and `map:` can also be a file path.
   Between the map's redshifts the shift is interpolated, below the lowest it is scaled by z / z_min as in
   SNANA, and above the highest the last one is used. The spread is about 0.02 mag at z = 0.5, 0.05 at
   z = 1 and 0.1 at z = 2, and most objects are slightly demagnified while a few are strongly magnified.
   The draws have their own random numbers, so nothing else changes. `SIM_DLMU` stays the distance
   without lensing. Strongly lensed classes (SNIa-Lensed) keep their own magnifications instead.
   The maps come with `scripts/fetch_sndata_root.py`.
3. **Observations.**  For every survey the pointings covering the object within the class's
   rest-frame window `window_rest` (stretched by 1+z, widened by the pre/post-detection days) are
   found.  Filters whose rest-frame wavelength coverage lies outside the model's SED range (less
   than `min_band_coverage` = 95% of the transmission) are skipped for that object.
   With `sed_extension` in the run file (off by default), the red limit is lifted: see
   "Infrared bands past a model's range" below.
4. **Fluxes.**  `model.evaluate_bandfluxes` gives the noiseless flux (`SIM_FLUXCAL_TRUE`),
   including host and Milky Way dust; the survey noise model adds noise; saturation is flagged.  Negative
   model fluxes are set to zero (`negative_flux: zero`, per image for lensed objects).  With `keep`, the noise is drawn for
   zero flux and the negative part is added back.
5. **Detection & trigger.**  An epoch is a detection if S/N >= 5 (PHOTFLAG 4096), or, for surveys with a
   `detection` section, with a probability that depends on S/N ({doc}`surveys`, "Detection efficiency").  An object is
   kept if a *trigger survey* has >= 2 detections at least 0.02 d apart.  The default trigger
   survey is LSST (`trigger.surveys: [LSST]`), so the sample is ELAsTiCC-like; other surveys'
   photometry is still recorded for every object.  `trigger.surveys: any` accepts objects detected
   by any survey, which yields a Roman-dominated, high-redshift selection (Roman's location-free,
   deep, 5-day cadence detects ~99% of objects).  The
   first detection carries PHOTFLAG 6144.  Objects that fail are counted in `NLC_GEN` only.
5b. **Follow-up.**  Follow-up surveys (JWST) observe objects after the trigger of their
   `trigger_survey` at fixed delays; they never influence the trigger.
6. **Windowing.**  With `--pre-detection-days X --post-detection-days Y` only observations in
   `[first detection - X, last detection + Y]` (all surveys, common time axis) are kept.
7. **Truth grid.**  The noiseless flux is evaluated every 0.5 days from the first to the last kept
   observation (or over the full model window with `truth.grid_span: model`) in every valid
   filter of every survey, including follow-up and truth-only bands (Euclid, JWST).
8. **Host galaxy.**  A COSMOS2020 galaxy within |dz| < 0.02(1+z) is chosen with probability
   proportional to stellar mass, SFR or the [Sullivan et al. (2006)](#ref-sullivan2006) A+B rate (class setting); its
   magnitudes are shifted to the object's distance; the transient is offset from the host
   following an exponential disk with the galaxy's half-light radius.  Host photo-z and errors use
   the LSST photo-z library of [Graham et al. (2018)](#ref-graham2018).  A spectroscopic redshift is assigned with
   50% probability for hosts with r < 22.5, or with `hosts.specz.model: tides` by the 4MOST TiDES host selection
   (see {doc}`hosts`); `REDSHIFT_HELIO` is the spec-z if present, else the photo-z.
9. **Spectrum** (only with `spectra:`). Objects TiDES would pick get one 4MOST spectrum, with the host's light in
   the fibre; a classifiable one can give the redshift (see {doc}`spectra`).

Model time extrapolation: zero flux before the first template phase; a linear-in-magnitude decline
(0.025 mag/day) after the last phase (e.g. SALT3 beyond +50 days).

Parallelism: batches of objects are simulated in forked worker processes (copy-on-write sharing
of survey tables and SED libraries), capped at 16 processes.

(sed-extension)=
## Infrared bands past a model's range

Every model's spectrum stops at some wavelength (its red edge, in the rest frame). By default a band
is skipped for an object when less than 95% of it lies inside the model's range at the object's
redshift, so nearby objects get no Roman F129-F184, Euclid J/H or JWST points from models that stop at
1.1 micron. The red edges of the classes are:

| Red edge (rest frame) | Classes |
|---|---|
| 0.92 micron | SNIa-SALT2 |
| 1.1 micron | most ELAsTiCC SNANA libraries (SLSN-I, TDE, PISN, ILOT, CART, SNIIn-MOSFIT, the `+HostXT_V19` classes) |
| 1.15-1.2 micron | SNII-NMF, SNII/SNIb/SNIc-Templates, SNIa-91bg |
| 1.49 micron | SNII-s11, SNIbc-s11 |
| 1.85-2.0 micron | SNIa-BayeSN, SNIa-SALT3, SNIa-SNEMO, SNIa-Lensed |
| 2.3-3.0 micron | KN_B19, SNIax, the Nugent and Hsiao templates, the redback classes, KN_K17 |

With `sed_extension: true` the spectrum continues past the red edge as a falling power law in f_nu,
matched to the model's mean flux over its last 100 Angstrom:

    f_nu(lambda) = f_nu(edge) x (lambda / edge)^-index,   index = 2 by default

An index of 2 is the Rayleigh-Jeans tail of a blackbody. Bands are then kept when 95% of them lies
between the model's blue edge and `max_wavelength` (no limit by default); the blue edge is unchanged.
Each PHOT point gets `SIM_SEDEXT`: the share of the band's transmission that lies past the model's
red edge (0: the band is inside the model; 1: the flux is all from the tail).

- **When to use it:** to get infrared points for every class, for example to train on Roman, Euclid
  or JWST data. Filter on `SIM_SEDEXT` to drop or down-weight points that rely on the tail.
- **How good the tail is:** it has no lines or second maxima (SNe Ia have one near 1.2 micron in the
  J band, which SALT3 and BayeSN model but a 1.1-micron template does not). Just past a hot
  photosphere's peak a blackbody falls more slowly than lambda^-2, so the tail tends to be too faint,
  not too bright.
- **Changes the sample:** a run with the option gives the trigger survey more bands (for example LSST
  y for SALT2), so which objects pass the trigger and their random numbers can change. Runs without
  the key give exactly the same results as before.
- **The training run file** (`configs/runs/training.yaml`, TRAIN_04) turns it on, with the default
  index and no wavelength limit. No PHOTFLAG bit is set; cut on `SIM_SEDEXT` instead.
- **Past about 3 micron** real supernovae have strong lines and sometimes dust emission that the tail
  doesn't have. Issue #124 collects infrared data and models to replace the tail there.
- **Same setting for every run of a dataset:** it is a compatibility key, so `add-survey` and appended
  runs use the dataset's setting (and refuse a run file with a different one).

