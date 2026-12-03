# Limitations and deviations from ELAsTiCC

* **Public inputs only.**  ELAsTiCC's NERSC-only inputs are replaced: cosmoDC2 HOSTLIB -> COSMOS2020
  hosts; LSST `baseline_v2.0` SIMLIB -> OpSim `baseline_v5.3.7`; KN_B19 uses the public POSSIS
  2019 grid instead of ELAsTiCC's BNS-M2-2COMP grid.
* **PS1 and Roman cadences are synthetic** (statistically realistic, not real pointing logs).
* **Time shifting** makes the surveys observe each object simultaneously in the simulation even
  though they operate in different years.
* **Redshifts**: TRAIN_01 is uniform in [0, z_max]; TRAIN_02 follows the ELAsTiCC2 volumetric
  rates (PISN rate approximated by the MD14 shape; lensed-SN rate is a constant fraction of SNe Ia).
* **Euclid and JWST** cadences/depths are approximate (published depths, synthetic schedules);
  every object is assigned a Euclid tier independently of its sky position, and JWST follow-up
  is applied to all LSST-triggered objects by default (`fraction`).
* **Model wavelength coverage** limits the red bands: NIRCam long-wave and MIRI bands are only
  filled where the SED model covers them (no infrared extrapolation).
* **Lensed SNe** use simple parametric magnification / delay distributions (no lens galaxy light,
  no microlensing).
* **redback classes** use blackbody-like spectra with approximate priors and rates, and a simple UV cutoff
  for the supernova-like ones (no spectral lines).
* **Non-transient classes** are planned but not yet included.
* **Host light** is not added to the photometry (difference imaging, as in ELAsTiCC).
* **Saturation** uses LightCurveLynx defaults (LSST, ZTF) and 13.5 mag for PS1.
* **SALT3 late times** use a 0.025 mag/day linear decline instead of SNANA's 2-exponential model.
* **WV07 host extinction** is approximated (exponential tau=0.334 + Gaussian core).
* **Rubin AVRO alerts, DIA source/forced-source schema and the non-transient classes** are not
  produced (the class/model design supports adding LCLIB-based variable classes later).
* **Roman noise** follows LightCurveLynx's implementation of Rose et al. (2025).
* **Known issue in ELYNX_TRAIN_01 and ELYNX_TRAIN_02, class KN_B19:** the POSSIS grid parameter
  `T0` (ejecta temperature, 3000-9000 K) overwrote the HEAD column `SIM_T0` (model explosion
  time).  Light curves, `SIM_PEAKMJD` and all other columns are correct; the explosion time is
  `SIM_PEAKMJD - peak_phase_B(template) * (1 + SIM_REDSHIFT_CMB)` (used by `elynx add-survey`).
  Fixed for new runs: colliding parameter names are written as `SIM_PAR_<name>` (e.g. `SIM_PAR_T0`).
* **DECam** (DES-like) cadence/depths are approximate and tiers are assigned independently of sky
  position (as for Euclid).
* **NaN rows in ELYNX_TRAIN_02** (and possibly TRAIN_01): a few hundred Roman rows have NaN `FLUXCAL`/`FLUXCALERR`
  (negative template flux gave a negative noise variance; fixed after TRAIN_03). Skip them. TRAIN_03 had 270 such
  rows, removed with `scripts/drop_nan_rows.py`. In the older datasets, rows with a negative true flux that is not
  NaN have slightly too small an error; those rows were left as they are in TRAIN_03.
