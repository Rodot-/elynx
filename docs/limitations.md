# Limitations and deviations from ELAsTiCC

Bugs are listed separately in {doc}`known_bugs`.

* **Public inputs only.**  ELAsTiCC's NERSC-only inputs are replaced: cosmoDC2 HOSTLIB -> COSMOS2020
  hosts; LSST `baseline_v2.0` SIMLIB -> OpSim `baseline_v5.3.7`; KN_B19 uses the public POSSIS
  2019 grid instead of ELAsTiCC's BNS-M2-2COMP grid.
* **PS1, Roman, DECam, ATLAS and BlackGEM schedules are synthetic** (statistically realistic, made from published
  numbers, not real pointing logs). Rubin, ZTF and SkyMapper use real or planned pointings.
* **Time shifting** makes the surveys observe each object simultaneously in the simulation even
  though they operate in different years.
* **Redshifts**: TRAIN_01 is uniform in [0, z_max]; TRAIN_02 and TRAIN_03 follow the ELAsTiCC2 volumetric
  rates (PISN rate approximated by the MD14 shape; lensed-SN rate is a constant fraction of SNe Ia).
* **Euclid and JWST** cadences/depths are approximate (published depths, synthetic schedules);
  every object is assigned a Euclid tier independently of its sky position, and JWST follow-up
  is applied to all LSST-triggered objects by default (`fraction`).
* **Model wavelength coverage** limits the red bands: NIRCam long-wave and MIRI bands are only
  filled where the SED model covers them. The run option `sed_extension` extends spectra past their
  red edge with a smooth power-law tail (no lines, no SN Ia second maximum), and flags those points
  with `SIM_SEDEXT` ({ref}`sed-extension`).
* **Lensed SNe** use simple parametric magnification / delay distributions (no lens galaxy light,
  no microlensing).
* **redback classes** use blackbody-like spectra with approximate priors and rates, and a simple UV cutoff
  for the supernova-like ones (no spectral lines).
* **Non-transient classes** are planned but not yet included.
* **Host light** is not added to the fluxes (difference imaging, as in ELAsTiCC). The run option `host_noise: true`
  adds only its Poisson noise ({doc}`hosts`).
* **Where transients sit in their hosts (TRAIN_01–03)** is the same for every class: the offset follows an
  exponential disk in a random direction (median offset of 1 host half-light radius for all 40 classes on
  TRAIN_03). Real tidal disruption events sit at the centre, kilonovae are often far out, long GRBs and
  superluminous supernovae sit on the brightest regions. No object is hostless, and superluminous
  supernovae, long GRBs and FBOTs get ordinary hosts (median log stellar mass about 10) instead of the
  dwarf galaxies they prefer. New datasets can use per-class host models instead ({doc}`hosts`); placing
  long GRBs and SLSNe on their hosts' brightest regions is still to do.
* **Host offsets use ground-based sizes.** The offsets in TRAIN_01–03 were drawn with COSMOS2020's ground-based
  galaxy sizes, which include the atmosphere's blur and are about twice the Hubble sizes. Objects therefore sit
  relatively far out on their galaxies (on TRAIN_03's host images, the median light at the object is 11% of the
  galaxy's peak).
* **Host images** (TRAIN_03_dev): one picture per galaxy, with colour gradients only for the 27% of
  hosts with a usable bulge+disk fit (TRAIN_03_dev only), Gaussian PSFs, HST noise kept in the pictures, and look-alike pictures for the 69% of objects whose host isn't in the HST sample (see
  {doc}`host_images`). Real survey stamps show the host at its catalogue redshift (only its brightness is matched to
  the object's), include real neighbours, and agree with the catalogue to about ±0.15 mag.
* **Atmosphere of made-up ground surveys** is fixed for the whole survey (one airmass and water vapour) unless a
  different atmosphere for every visit is turned on (off by default; [#57](https://github.com/Rodot-/elynx/issues/57)),
  uses one site's absorption curves (Cerro Pachón) and keeps the optical water vapour
  fixed. Sets A and B have no atmosphere at all. Among the real surveys, the ZTF curves have no atmosphere while the
  LSST, Pan-STARRS1 and DECam curves do. LSST, ZTF, Pan-STARRS1, DECam and ATLAS can have a different atmosphere
  for every visit ([#172](https://github.com/Rodot-/elynx/issues/172)). Pan-STARRS1's and DECam's airmass is drawn
  from the site, because their made-up schedules have no time of night; the airmass of the atmosphere in the ATLAS
  curves isn't published (1.2 assumed). SkyMapper and BlackGEM keep their curves' fixed atmosphere.
* **Saturation** uses LightCurveLynx defaults (LSST, ZTF) and 13.5 mag for PS1.
* **SALT3 late times** use a 0.025 mag/day linear decline instead of SNANA's 2-exponential model.
* **WV07 host extinction** is approximated (exponential tau=0.334 + Gaussian core).
* **Rubin AVRO alerts, DIA source/forced-source schema and the non-transient classes** are not
  produced (the class/model design supports adding LCLIB-based variable classes later).
* **Roman noise** follows LightCurveLynx's implementation of [Rose et al. (2025)](#ref-rose2025).
* **DECam** (DES-like) cadence/depths are approximate and tiers are assigned independently of sky
  position (as for Euclid).
* **When and in which bands an object is seen gives away much of its class.** A small test model that sees only the
  times and bands of the points (no flux, no errors, no host) gets a balanced accuracy of 0.36 on TRAIN_03's 12 broad
  classes (chance 0.083; measured 2026-12-05 with `elynx_data`). Some of this is real (for example, which band detects
  an object first). Some may come from how the simulation chooses time windows and follow-up. Not yet explained; see
  the `elynx_data` README.
* **Details that aren't transient physics tell elynx and ELAsTiCC apart.** Benchmark T2 ({doc}`benchmarks`) finds
  every class told apart almost perfectly (AUC 0.99-1.00 on TRAIN_03_dev). The leading features are the host photo-z
  error (COSMOS2020's own, wide errors in elynx; a narrow spread, missing for 31% of objects, in ELAsTiCC) and the share of visits within one
  night (different Rubin schedules); the light-curve shape alone still gives 0.87-0.96, led by the sparse y band.
  A model trained on one can learn these details instead of the physics. Run `elynx bench domain` on any new dataset
  to see which details a model could latch onto.
* **Made-up surveys of set A don't cover every real survey.** Their filters are all symmetric and bluer than
  1.9 micron, so lopsided real filters and JWST's infrared bands are outside what a model trained on set A has seen
  (see {doc}`roadmap`).
