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
| 1.49 micron | SNII-s11, SNIbc-s11 (retired) |
| 1.85-2.0 micron | SNIa-BayeSN, SNIa-SALT3, SNIa-SNEMO, SNIa-Lensed |
| 2.3-3.0 micron | KN_B19, SNIax, SNII-P18, SNIbc-P18 (2.5), the Nugent and Hsiao templates, the redback classes, KN_K17 |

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
- **The training run file** (`configs/runs/training.yaml`, ELYNX_FULL_01) turns it on with `index: 1.2`
  and the late-phase shape (below), and no wavelength limit. No PHOTFLAG bit is set; cut on `SIM_SEDEXT`
  instead.
- **Same setting for every run of a dataset:** see the end of this section.

### How far off the tail is: real JWST spectra

Issue [#124](https://github.com/Rodot-/elynx/issues/124) compared the tail with every public JWST NIRSpec
spectrum of four nearby supernovae: SN 2021aefx (SN Ia) and SN 2022acko, SN 2023ixf and SN 2024ggi (Type II).
Each spectrum was cut at a model edge, continued as the tail, and the JWST band fluxes compared. With the edge at
2.5 micron (real minus tail, in magnitudes; negative means the real supernova is brighter):

| Supernova | Days after explosion | F277W | F356W | F444W |
|---|---|---|---|---|
| Type II (3 SNe) | 33-55 | −0.1 | −0.3 | −0.5 |
| Type II (3 SNe) | 250-390 | −0.2 to +0.2 | −0.2 to −1.2 | −2.2 to −2.4 |
| SN Ia (2021aefx) | 274, 390 | −1.6 | −2.9 | −3.1 |

- **The λ⁻² tail is always too faint**, and much too faint at late phases.
- **Early phases:** a shallower tail, `index: 1.2`, matches the three Type II SNe in F356W and F444W to about
  0.05 mag. No early JWST spectrum of an SN Ia or Ib/c is public yet, so 1.2 is used for every class.
- **Late phases:** no power law works: emission lines, the CO band at 4.6 micron and new dust make the SN
  1-3 mag brighter at 3.5-5 micron.

### Late-phase shape

With `late_shape`, supernovae get a measured shape past 2 micron on top of the tail at late phases:

```yaml
sed_extension:
  index: 1.2
  late_shape: true           # or {start: 100, full: 230}: rest-frame days after the model's t0
```

- **The shapes** (`src/elynx/models/late_ir_shapes.csv`, made by `scripts/build_late_ir_shapes.py`) are the
  median JWST spectra at 250-400 days after explosion, 2.0-5.1 micron: SN 2021aefx at +273 and +390 days for
  SNe Ia, and SN 2022acko (+369), SN 2023ixf (+253, +374) and SN 2024ggi (+286, +386) for Type II.
- **How it's applied:** past the larger of the model's red edge and 2 micron, the tail is multiplied by how much
  brighter the shape is than the same power law (1 at that wavelength, so there's no jump). Past 5.1 micron the
  power law continues. Nothing changes inside the model's own range.
- **When:** blended in linearly from `start` (100 days after t0) to `full` (230 days). For most models t0 is
  near peak, so that's about 115-250 days after explosion. Before `start` the tail is unchanged.
- **Which classes:** SNe Ia (every `SNIa-*` class except SNIa-CSM, and SNIax) get the SN Ia shape. Type II and
  stripped-envelope SNe (`SNII*`, `SNIb*`, `SNIc*`, except the interacting IIn, Ibn, Icn and CSM classes) get
  the Type II shape; no late JWST spectrum of an SN Ib/c is public yet, so this is an approximation for them.
  Other classes keep the plain tail.
- **How good it is:** for Type II, building the shape without one supernova and testing it on that one, the
  band error past 2.5 micron drops from 1.3 to 0.6 mag on average (30 band and epoch comparisons). The
  supernova-to-supernova scatter (about 0.5 mag) stays. For SNe Ia there's only one supernova, so it can't be
  tested this way.
- **For ELYNX_FULL_01** the JWST follow-up ends 180 days after the trigger, so the shape is mostly partly
  blended in.

### Same setting for every run of a dataset

`sed_extension` is a compatibility key, so `add-survey` and appended runs use the dataset's setting (and
refuse a run file with a different one).


## False (bogus) detections

Real difference-imaging pipelines also report detections that aren't real changes in brightness: badly subtracted
stars and galaxies, cosmic rays and bad pixels. elynx can add them to light curves (issue
[#90](https://github.com/Rodot-/elynx/issues/90)). It's off by default; turn it on with a `bogus` section in the run
file:

```yaml
bogus:                      # null (default): off; {} uses every default below
  density_per_deg2: {}      # survey label -> false detections per visit per square degree, e.g. {LSST: 237}
  radius_arcsec: 1.0        # a false detection this close lands on the object
  host_factor: 0.0          # more on bright hosts (0: spread evenly on the sky)
  snr_slope: 3.0            # how fast brighter false detections get rarer
  snr_max: 100.0
  count_for_trigger: false  # false: they never set off the trigger
```

- **How many:** each visit has a chance of density × π × radius² that a false detection lands on the object.
  Each survey's own density is in its file: LSST 450 per square degree per visit (the design value,
  {ref}`Jones et al. 2018 <ref-jones2018>`) and ZTF 160 (rough, from its candidate counts:
  {ref}`Duev et al. 2019 <ref-duev2019>`). Other surveys have none unless the run file sets one. At LSST's value,
  about 1 visit in 9,000 gets one, so about 1% of objects.

  | Survey | Value | Source |
  |---|---|---|
  | LSST | 237 (one visit), 344 (all visits) | [DMTN-006](https://dmtn-006.lsst.io/), the early LSST pipeline on DECam data |
  | LSST | at most 450 (design value; plain noise alone gives about 60) | {ref}`Jones et al. 2018 <ref-jones2018>` |
  | LSST | 700 before quality flags, 68 after | [Sánchez et al. 2024](https://iopscience.iop.org/article/10.3847/1538-4357/ad3635) (source injection) |
  | ZTF | about 160 (about 6 million candidates a night with real/bogus score > 0.1) | {ref}`Duev et al. 2019 <ref-duev2019>` |

- **On bright hosts:** real false detections crowd onto bright galaxy cores, because subtraction leftovers grow
  with the host's light. With `host_factor` > 0 the chance is multiplied by 1 + host_factor × (the host's light
  under the PSF ÷ the point's flux error). That needs `host_noise`. There's no published value for it, so it's
  off unless set.
- **Flux:** the false detection's S/N is drawn above the survey's detection limit, mostly near it: the share
  brighter than a given S/N falls as S/N^-3 (`snr_slope`). That S/N times the point's error is added to
  `FLUXCAL`, as forced photometry would measure it.
- **Marking:** the point gets the normal detection bit in `PHOTFLAG`, so it looks real. The truth is in
  `SIM_BOGUS` (PHOT): 1 when the point is detected only because of the false detection, 2 when it landed on a
  point detected anyway. HEAD gets `SIM_NBOGUS_<SURVEY>`, the number of both kinds.
- **Trigger:** points with `SIM_BOGUS` = 1 don't count for the trigger, the first-detection flag (2048) or the
  detection window (`MJD_DETECT_FIRST`/`LAST`), unless `count_for_trigger: true`. `NDET_<SURVEY>` counts them,
  as a pipeline would.
- **Nothing else changes:** the draws use their own random numbers, so the same run with and without false
  detections gives the same objects and the same flux everywhere else.
- **Same setting for every run of a dataset:** it is a compatibility key, like `sed_extension`.
- **Scores:** each detection can also get a real/bogus score (next section).

## Real/bogus scores

Real alert streams give every detection a score from 0 (an artefact) to 1 (a real change in brightness): Rubin's
`reliability` and ZTF's `drb`. Brokers often drop detections below a chosen score. elynx can give every LSST and ZTF
detection a made-up score in the PHOT column `SIM_RB` (issue [#176](https://github.com/Rodot-/elynx/issues/176)).
It's off by default and on, without a cut, in the ELYNX_FULL_01 run file (`configs/runs/training.yaml`). Turn it on with
an `rb_score` section in the run file:

```yaml
rb_score:                   # null (default): off; {} uses every default below
  cut: null                 # e.g. 0.5: detections scored lower lose their detection flag
  snr_drop: 2.0             # how much lower real detections score near the detection limit
  snr_scale: 3.0            # ... fading over this many units of S/N above it
  host_drop: 1.0            # how much lower real detections score on hosts brighter than them
  surveys: {}               # survey label -> {real: [mu, sigma], bogus: [mu, sigma]}
```

- **The score** is 1 / (1 + e^-y), with y drawn from a normal distribution: one for real detections, another for
  false ones (`SIM_BOGUS` = 1, previous section). Each survey's file holds its two, fitted to published rates:

  | Survey | Real | False | Fitted to |
  |---|---|---|---|
  | ZTF | 8.33 ± 3.64 | −5.23 ± 2.76 | at a cut of 0.5, 1.1% of real detections are lost and 2.9% of false ones kept; at 0.65, 1.7% each ({ref}`Duev et al. 2019 <ref-duev2019>`) |
  | LSST | 3.36 ± 2.0 | −2.58 ± 2.0 | 93.1% purity and completeness at 0.596 (model v0.3, [DMTN-337](https://dmtn-337.lsst.io/)); rough, as the note shows no score distributions |

- **Near the limit and on bright hosts:** both sources find that real detections at low S/N score lower. A real
  detection's centre is lowered by `snr_drop` × e^-(S/N − limit)/`snr_scale` (2 at the limit, 0.7 at 3 units above
  it), and by `host_drop` × ln(1 + host ÷ flux) when `host_noise` gives the host's light under the PSF. These two
  shapes are made up; the published rates are matched far above the limit.
- **How many are lost:** in a run of 200 SNe Ia, a cut at 0.5 would drop 11% of LSST's detections: 18% of those
  below S/N 7 and 6% of those above S/N 20.
- **The cut** (`cut`) removes the detection flag from points scored below it, before the trigger, as a broker
  filtering on the score would see them. Fewer objects may then trigger. `SIM_RB` is kept for every detection, so
  a stricter cut can still be applied to the data later.
- **Nothing else changes:** the scores use their own random numbers. Without a cut, the same run with and without
  scores gives the same objects, fluxes and detections.
- **Same setting for every run of a dataset:** it is a compatibility key, like `bogus`.
