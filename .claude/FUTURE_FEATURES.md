# Future features — planning document

GitHub issues (2026-12-10): every planned feature has one. Swift #22, JWST host stamps #25, made-up survey gap #26, per-object surveys #27 (G5), TRAIN_04 #28, host placement by class #29 (K step 5), host colour gradients/stamps #30, D7 host effects #31, C leftovers #32, D1 non-transients #33, D2 test-set mode #34, D3 alerts #35, D4 surveys #36, D5 spectra #37, D6 efficiency #38, D8 HATS/Zenodo #39, D9 ELAsTiCC comparison #40, D10 performance #41, SELDON later steps #42, remaining type checking #43.

## DECISIONS (user, 2026-12-01) — these override the options discussed below
* All suggestions in sections A-D are to be incorporated (transients first).
* **Redshift default = expected observed distribution** (`redshift.distribution: rate`);
  `uniform` and `rate_weighted_uniform` remain options.
* **Class sizes default = relative rates** (`class_sizes: rate`, with a total `n_total`).
  User can instead give one number for all classes (`--n N`, today's behaviour) or a per-class
  mapping (`--n-class SNIa-SALT3=5000 --n-class KN_B19=200`, or `class_sizes: {..}` in YAML).
* **Euclid: both** truth-only bands and simulated observations (Wide snapshot + Deep Fields).
* **JWST: both** truth-only bands and simulated observations, cadence = **LSST-triggered
  follow-up** (configurable delays after MJD_TRIGGER, filters, depths).
* **Priority: transient models** — more models are welcome even for classes already covered
  (model-systematics variants: SALT2/BayeSN/Hsiao Ia, sncosmo/snana/V19 CC variants, redback
  physics models, Whalen PISN, ...).  Non-transient classes come later.
* **New features go into a new dataset** (TRAIN_01 stays frozen).
* **Output directory must be given explicitly at run time** (`--output-dir PATH`, required).
  If it already exists -> error, unless `--overwrite` is passed, in which case a warning is
  printed and the run proceeds.  (Implementation note: with `--overwrite` the existing
  per-model folders being regenerated are removed first, so stale chunk files cannot mix with
  new ones; other folders are left untouched and the summary files are merged.)
* Code changes start only after the final TRAIN_01 run has finished.

### Confirmed defaults (user, 2026-12-01)
* `n_total: 200000` for rate-based sizes, `min_per_class: 100`.  Relative rates = rate integrated
  over the redshift range x survey area x time, times the trigger efficiency measured on a pilot
  batch (so sizes reflect *observed* rates).
* **`--append`** adds classes to an existing dataset without `--overwrite`, and MUST record
  provenance showing the data were appended later:
  - every appended model's `.README` gets an `APPEND` block (date/time, git commit, elynx version,
    full run config, original dataset creation date);
  - FITS headers of appended files carry `APPENDED = T`, `APPEND_DATE`, `ELYNXGIT`;
  - Parquet files get the same as key-value metadata;
  - `A_MODEL_SUMMARY.TXT/.json` gain `RUN_ID`, `RUN_DATE`, `APPENDED` per model;
  - a top-level `A_HISTORY.TXT` log lists every run (create / overwrite / append) with date,
    command line, git commit and models written;
  - HEAD gets a `SIM_RUN_ID` column so individual objects can be traced to their run.
  - `--append` refuses to touch a model folder that already exists (needs `--overwrite`), and
    refuses if the run config is incompatible with the original (different surveys, trigger,
    cosmology) unless `--force-append` is given (warning + note in A_HISTORY).


Written 2026-12-01 while the final 10k run was in progress.  No code was changed for this plan.
Requested by the user: (A) observed-like redshift distribution, (B) Euclid + JWST filters,
(C) additional transient models.  (D) lists my further suggestions.  Section E proposes an order.

---------------------------------------------------------------------------------------------------
## A. Redshift distribution option: "expected observed" instead of uniform

### Goal
`redshift.distribution: uniform | rate | rate_weighted_uniform` (CLI `--zdist`).

### Physics
Expected observed number per unit redshift for a class:

    dN/dz = R(z) / (1+z) * dV_c/dz * Omega * T_obs * eps(z)

* `R(z)`: volumetric rate (yr^-1 Mpc^-3), class specific.
* `1/(1+z)`: cosmological time dilation of the rate.
* `dV_c/dz * Omega`: comoving volume in the survey solid angle (astropy cosmology).
* `eps(z)`: detection/trigger efficiency — NOT put in by hand: the trigger already applies it.
  So we sample the *intrinsic* rate distribution `R(z)/(1+z) dV/dz`, and the trigger turns it into
  the observed distribution automatically.

### Rate models (reuse ELAsTiCC2's DNDZ choices, read from the saved READMEs)
| Key | Form | Used by (ELAsTiCC2) |
|---|---|---|
| `powerlaw` | R0 (1+z)^alpha  (e.g. SN Ia Frohmaier+2019: 2.27e-5, 1.7; already in LightCurveLynx `snia_volumetric_rates`) | SN Ia, KN (POWERLAW 320e-9, 0) |
| `md14` | Madau & Dickinson 2014 SFR shape x R0 | SLSN, CART, SNIax |
| `cc_s15` | Strolger et al. 2015 CC rate x ALLSCALE (per-subtype fractions) | all CC SNe, ILOT |
| `tde` | ELAsTiCC TDE rate (1e-6 x declining with z) | TDE |
| `pisn_plk12` | Pan, Loeb & Kasen 2012 | PISN |
| `table` | user-supplied (z, R) file | anything |
Each class YAML gets a `rate:` block (copied from ELAsTiCC2 `DNDZ`/`DNDZ_ALLSCALE` keys).

### Modes
1. **`rate`**: draw z from the normalised `R(z)/(1+z) dV/dz` on [z_min, z_max] (inverse-CDF on a
   fine grid).  The output redshift histogram is then the realistic observed one.  Faint
   classes become strongly low-z dominated -> efficiency rises, run time falls.
2. **`rate_weighted_uniform`** (recommended default when realism is wanted): keep uniform
   generation but store `SIM_RATE_WEIGHT = p_rate(z)/p_uniform(z)` in HEAD.  One dataset then serves
   both uses (weight to get the observed distribution); no extra simulation.
3. **Relative class mix** (optional, `mix: rate`): set `n_per_class` from rate x volume x survey
   time instead of a fixed N, reproducing ELAsTiCC's realistic class imbalance (e.g. a "test-set"
   style sample).  Also lets us print **expected yields per year** per survey (`elynx yields`).

### Interplay
* z_max cut stays (pure efficiency gain; the rate pdf is just truncated where eps = 0).
* Peak-time spread: with `rate`, t0 stays uniform in the survey window (unchanged).
* Tests: integrate the sampled histogram vs analytic pdf (KS test); weights average to 1.

### Effort: ~1 day.

---------------------------------------------------------------------------------------------------
## B. Euclid and JWST filters

### Key question for the user
"Including filters" can mean two different things — both are planned, as separate switches:

1. **Truth-only filters ("virtual surveys")** — noiseless model flux on the 0.5-day TRUEGRID
   (and optionally at the epochs of the real surveys) in Euclid / JWST bands, no simulated
   observations.  Cheap, model-only, useful for training/forecasting.
2. **Simulated observations with realistic cadence and noise** — needs a cadence model:
   * **Euclid**: Wide Survey is essentially single-epoch (1-2 visits/field; VIS + NISP Y,J,H
     depths ~24.5-26) -> mostly "a random snapshot"; **Euclid Deep Fields** (EDF-N/S/Fornax,
     ~50 deg^2) get ~30-50 visits over ~6 years -> a location-free survey like Roman.
   * **JWST**: no survey cadence; realistic options are (a) JADES/COSMOS-Web-like deep-field
     transient programmes (2-4 epochs, ~1 yr apart, NIRCam F090W-F444W, depth ~29-30),
     (b) "follow-up" mode: N epochs triggered after the LSST trigger (configurable delays).

### Implementation
* Passbands: LightCurveLynx `PassbandGroup.from_svo` (verified available on SVO):
  Euclid `VIS.vis`, `NISP.Y/J/H`; JWST NIRCam 29 filters (`JWST/NIRCam.F070W` ... `F480M`),
  MIRI 13 filters (F560W-F2550W).  Cache in `data/passbands/`.
* New `SurveySetup` builders: `euclid.py` (EDF location-free + Wide snapshot), `jwst.py`
  (deep-field programme or follow-up mode), each with a `MaglimObsTable`-style noise model from
  published exposure-time-calculator depths (ETC numbers stored in the YAML).
* New `truth.extra_filters: [Euclid/VIS.vis, JWST/NIRCam.F200W, ...]` for truth-only bands.
* **Wavelength coverage caveat**: most SED libraries stop at 1.1-2.5 um rest-frame
  (SALT3-NIR 2 um, MOSFiT 1.1 um, V19 ~2.5 um, POSSIS 2.3 um).  JWST/NIRCam long-wave and all of
  MIRI are only covered at high z.  Options: (a) keep current rule (band skipped if <95% covered);
  (b) optional Rayleigh-Jeans / blackbody tail extrapolation from the reddest model wavelengths
  (LightCurveLynx `wave_extrapolation`), flagged as `SIM_IR_EXTRAP=1`.  Recommend (a) default,
  (b) opt-in.
* MIRI rest-frame >5 um also needs dust re-emission physics (not in any model here) -> leave MIRI
  truth-only and clearly flagged.

### Effort: truth-only ~0.5 day; Euclid EDF + Wide cadence ~1 day; JWST programme/follow-up ~1 day.

---------------------------------------------------------------------------------------------------
## C. Additional transient models

### Already available, low effort (no new data or packages)
| Model | Source | Notes |
|---|---|---|
| **BayeSN** SN Ia | LightCurveLynx `BayesnModel` (needs `bayesn` package) | alternative Ia model, optical+NIR, good for Roman/Euclid |
| **SALT2 / Hsiao / SNEMO / SUGAR** Ia | sncosmo built-ins (salt2 8, hsiao 4, snemo 3, sugar 1) | model-systematics variants of the Ia class |
| **V19 templates via sncosmo** | sncosmo `v19-*` (132 sources) | cross-check of our SNANA-V19 path |
| **Nugent / s11 / snana** templates | sncosmo (9 + 8 + 82 sources) | extra CC diversity, SN Ia-91T, 91bg, IIL |
| **Whalen PISN** | sncosmo `whalen-*` (8) | alternative PISN |
| **Strongly lensed SNe** | LightCurveLynx `strong_lens_model` (+`caustics_lens_system`) | multiple images + time delays; important for Roman/LSST |
| **GoPreaux** models | LightCurveLynx `GoPreauxModel` | need to check which model grids are public |

### Via LightCurveLynx wrappers (new conda/pip packages)
| Model | Wrapper | Physics |
|---|---|---|
| **redback** library | `RedbackWrapperModel` | kilonovae (Metzger, Bulla-surrogate, two-component), magnetar-powered SLSNe, Arnett, CSM interaction (Ibn/Icn/IIn), shock cooling, TDE (MOSFiT/Mockler), GRB afterglows (afterglowpy), FBOT/LFBOT models |
| **MOSFiT** | `MOSFiTWrapperModel` | regenerate MOSFiT models on the fly instead of fixed grids. **Skipped** (user, PR #131, 2026-12-19): not on conda-forge, and redback plus the PLAsTiCC grids cover its models |
| **microlensing** | `PyLIMAWrapperModel`, BAGLE, VBMicrolensing | ELAsTiCC uLens classes. **Moved to #33** (user, PR #131, 2026-12-19); the packages are not on conda-forge |

### Literature classes not in ELAsTiCC (candidates)
* **Fast blue optical transients / LFBOTs** (AT2018cow-like) — redback FBOT/magnetar models.
* **SNe Ibn / Icn** — CSM-interaction models (redback) or template sets (Hosseinzadeh+2017).
* **SNe Ia-CSM**, **SN 1991T/03fg (super-Chandra)** — sncosmo/snana templates.
* **Luminous red novae / ILRTs** — complement the ILOT class.
* **GRB afterglows / orphan afterglows** — afterglowpy via redback; relevant for Rubin.
* **Shock-breakout / shock-cooling** early emission — redback; relevant for ZTF/ULTRASAT-like cadence.
* **Superluminous SNe II**, **pair-instability** variants, **AT2017gfo-like KN** with viewing
  angle tied to GW detectability (for GW-triggered samples).

### Infrastructure needed
* A `kind: sncosmo` builder (any sncosmo source + parameter priors in YAML) — covers ~250 models.
* A `kind: redback` builder (model name + YAML priors -> LightCurveLynx `RedbackWrapperModel`).
* Optional dependencies per kind; `elynx list-classes` shows which are runnable.
* Per-class validation script (peak-mag distribution vs literature, like the V19 check).

### Effort: sncosmo kind + 5-6 classes ~1 day; redback kind + 4-5 classes ~2 days (+ install).

---------------------------------------------------------------------------------------------------
## D. My further suggestions (ranked by value / effort)

1. **Non-transient ELAsTiCC classes** (the plan already allows it): AGN (LightCurveLynx `AGN`,
   or ELAsTiCC CLAGN), RR Lyrae / Cepheid / delta Scuti / EB (LCLIB from PLAsTiCC Zenodo,
   LightCurveLynx `MultiLightcurveTemplateModel.from_lclib_file`), M-dwarf flares
   (LightCurveLynx `MDwarfFlareModel`), microlensing, dwarf novae.  Completes ELAsTiCC parity.
2. **Survey-wide "test-set" mode**: rate-based class mix + realistic sky/time distribution in one
   stream (ELAsTiCC test set analogue); pairs with feature A.
3. **ELAsTiCC alert/DIA output**: LSST AVRO alerts (elasticc.v0_9_1 schema) and
   DiaSource/DiaForcedSource tables for broker testing.
4. **More surveys**: ATLAS (public cadence statistics), Argus and SkyMapper (LightCurveLynx has
   ObsTables), LS4, BlackGEM, ULTRASAT/UVEX (UV, early shock cooling).  Real Roman HLTDS APT file
   when published.
5. **Spectra**: LightCurveLynx spectrograph support -> 4MOST/TiDES-like classification spectra and
   a realistic spec-z selection function (replacing the simple r<22.5, 50% rule).
6. **Detection-efficiency curves** per survey (e.g. LSST DIA efficiency vs S/N) instead of a hard
   S/N >= 5 cut; image-subtraction artefacts / bogus fraction.
7. **Host-galaxy improvements**: host light in the photometry noise (Poisson term near nucleus),
   host SED in the truth tables, weak-lensing magnification (ELAsTiCC LENSDMU), peculiar velocities.
8. **Data access**: HATS/LSDB export (LightCurveLynx `write_results_as_hats`) for very large runs;
   checksums/manifest and a Zenodo packaging script.
9. **Validation against ELAsTiCC**: download a few ELAsTiCC2 training FITS (public) and compare
   peak-mag, duration, colour and redshift distributions per class (automated report).
10. **Performance**: DONE in part (#41, PR #64): templates are built straight from their grid in
    seconds (was 6-15 min for KN_K17/SNIax), so no disk cache is needed; text columns and dust
    curves made faster too. JAX/GPU: not added (SED evaluation is under 10% of run time; only
    LightCurveLynx's SALT2 has a JAX version). Reminder to report the slow loop upstream: #65.

---------------------------------------------------------------------------------------------------
## E. Implementation order (revised after the user's decisions)

Each milestone: code + unit tests + docs page update + a small check run; commit per milestone.

0. **Run/IO safety**: required `--output-dir`, exists -> error, `--overwrite` -> warning (+ clean
   regenerated model folders); new dataset version `ELYNX_TRAIN_02`.
1. **A. Redshift & class sizes**: `rate` default, `uniform`, `rate_weighted_uniform`
   (`SIM_RATE_WEIGHT`); per-class `rate:` blocks from the ELAsTiCC2 DNDZ keys;
   `class_sizes: rate | {mapping}` + `--n` / `--n-class` / `--n-total`; pilot-batch efficiency
   estimate; `elynx yields` command (expected observed numbers per year per survey).
2. **C1. More transient models (priority)**: `kind: sncosmo` (SALT2, Hsiao, SNEMO, SUGAR,
   Nugent, s11, snana, v19, Whalen) -> Ia / CC / PISN model-variant classes; strongly lensed SNe
   (LightCurveLynx); BayeSN.
3. **B. Euclid & JWST**: truth-only bands (SVO filters) + IR-extrapolation flag; Euclid Wide
   snapshot + Deep Fields (location-free) cadences; JWST LSST-triggered follow-up (epochs at
   configurable delays after MJD_TRIGGER, NIRCam filters, ETC depths).  Follow-up = a new survey
   type evaluated *after* the trigger.
4. **C2. `kind: redback`**: FBOT/LFBOT, Ibn/Icn (CSM), magnetar SLSN, shock cooling, GRB
   afterglows, extra kilonova models.
5. **D**: non-transient classes, test-set mode, alerts, more surveys, spectra, efficiency curves,
   host improvements, HATS export, ELAsTiCC comparison, model-build caching.

New GENTYPE / classId assignment for classes outside ELAsTiCC2: use 100+ GENTYPEs and the
closest ELAsTiCC2 taxonomy node (e.g. FBOT -> 2230 "Fast"), documented in classes.md.

### Status (2026-12-02)
- 0, 1, 2, 3: done (commit 2dd09c0 + BayeSN phase-range fix); used by ELYNX_TRAIN_02.
  Not done from 2/3: SNEMO/SUGAR/s11/v19 sncosmo classes (easy to add via `sncosmo_templates`),
  IR-extrapolation flag (truth bands are simply masked where the model has no coverage).
- 4 (redback): done for TRAIN_03 (8 classes; see docs/classes.md). 5 (D items): not started.

## Open questions for the user (answered 2026-12-01, see DECISIONS)
1. Default redshift mode: keep `uniform`, switch to `rate`, or `rate_weighted_uniform` (store weights)?
2. Should class sizes stay fixed (10k each) or follow relative rates (realistic imbalance)?
3. Euclid/JWST: truth-only bands, simulated observations, or both?  For JWST, deep-field
   programme cadence or LSST-triggered follow-up?
4. Which new transient classes matter most (FBOT, Ibn/Icn, afterglows, lensed SNe, BayeSN, ...)?
5. Should new classes/surveys go into a new GENVERSION (e.g. ELYNX_TRAIN_02), leaving TRAIN_01 frozen?

## F. Add surveys to an existing dataset + DECam (user, 2026-12-02)
Do NOT start until ELYNX_TRAIN_02 has finished (no code changes during production runs).

1. `elynx add-survey -d <dataset> --survey <name> [--class ...] [--seed-tag ...]`
   - Rebuild each object's model state from HEAD (`SIM_*` setters + RA/DEC/SIM_REDSHIFT_CMB/SIM_T0/
     SIM_DLMU/SIM_MWEBV, lensing SIM_lens_*); new survey's tshift/field group/noise from
     SeedSequence([seed, crc32(class), crc32("addsurvey:"+name)]).
   - Refactor simulate_batch's per-survey observation block into a shared function (numerics unchanged).
   - Append PHOT rows (FITS: rewrite PHOT + PTROBS pointers per chunk; parquet: rewrite file), HEAD cols
     NOBS/NOBS_<S>/NDET_<S>/TRIGGER_<S>/SIM_TSHIFT_<S>(/SIM_FIELDGROUP_<S>), truth grid rows on the
     existing grid span.
   - Provenance: A_HISTORY ADD_SURVEY line, run record in A_DATASET.json, FITS/parquet keys
     (ADDSURV, ADDDATE), per-model README note.  New survey is never a trigger (documented).
   - Store class-config hashes in A_DATASET.json; refuse on mismatch unless --force.
   - Refuse if the survey is already in the dataset (unless --overwrite-survey, which drops its rows first).
   - Validation test: rebuilt true fluxes for an existing survey == stored SIM_FLUXCAL_TRUE.
   - Atomic per chunk (write temp, rename) and resumable (skip chunks already carrying the survey).
2. DECam survey (`configs/surveys/decam.yaml`, label DECAM):
   - Passbands: SVO CTIO/DECam.{u,g,r,i,z,Y} -> data/passbands/svo.
   - Default cadence: DES-SN-like, 10 fields (C1-3, E1-2, S1-2, X1-3; X3/C3 deep), griz, ~7 d
     cadence, ~6-month seasons x 5 years, single-epoch depths ~23.5 shallow / ~24.5 deep (Kessler+15,
     Smith+20); all configurable (fields, cadence, depths, seasons, or an external obs-log file).
   - Not a trigger survey.  Time shift random like ZTF/PS1.
3. Apply to ELYNX_TRAIN_02 with add-survey; add decam to train_02.yaml-derived configs for future runs.

### Status F (2026-12-02)
- Done: `elynx add-survey` (commit dc2e426) and DECam (DES-like SN fields + Wide). Applied to ELYNX_TRAIN_02
  (log output/train_02_decam.log). Follow-up and truth-only surveys are supported by add-survey too.

## G. Made-up surveys (user request 2026-12-03; after the data API works)

Status: IN PROGRESS from 2026-12-06 on branch `madeup-surveys`. Detailed plan and decisions: `.claude/MADEUP_SURVEYS_PLAN.md`.
Status 2026-12-08: parts A (code) and B (elynx_data) merged (PRs #6, #7); set A on TRAIN_03 (PR #9). Real-survey
comparison done: the gap comes mostly from the filter "skew" card feature (always ~0 for set A's symmetric filters;
holding it fixed: LSST 0.18 -> 0.50, real without JWST 0.20 -> 0.52), plus JWST/infrared outside set A's range
(set A pivots < 1.95 micron), plus ZTF/PS1 being shallow (a real limit). Fix options awaiting the user's choice:
(1) elynx_data warning for card features constant in training but varying at test; (2) set B with lopsided /
real-like filters, wider wavelength (to ~5 micron) and depth ranges (babybunny has room; the NVMe has ~28 GB left);
(3) drop skew for now. Numbers: output/analysis/xsurvey_per*.json on the main machine.

Goal: "observe" objects with invented surveys (own schedule, filters, properties), so models can be trained and tested on
many different surveys, not just the seven real or planned ones.

1. Survey file: `builder: custom` YAML, one per survey, or a random recipe.
   - Filters: top-hat, Gaussian, smooth-edged, from a file, or a real filter shifted/stretched; throughput level.
   - Schedule: cadence, seasons, filter order, gaps, weather loss, deep/wide tiers, footprint (or location free), or a visit table.
   - Properties: aperture, pixel size, PSF width and scatter, sky level, read noise, gain, exposure time, saturation, depth.
     Depth is either given or computed from the others, never both; warn when they disagree.
2. Random surveys: `elynx make-surveys --n 20 --seed 1` draws recipes from ranges in a config and writes the YAML files.
   Reject physically impossible ones (for example deeper than the aperture allows).
3. Use them two ways: in `elynx generate`, or with `elynx add-survey` on an existing dataset. add-survey rebuilds each object's
   spectrum from HEAD, so new filters are exact. They never trigger by default (selection unchanged).
   A `custom` survey could trigger in new datasets only.
4. A survey card (ML_API_PLAN 3.9) is exported for each, marked `made_up: true`.
5. Per-object random surveys (a different survey for each object) as a later option; labels and cards must then be stored per object.
6. Splits for the data API: train on some made-up surveys, test on others and on the real ones.
Checks: measured depth matches the request; a copy of DECam or ZTF made this way matches the built-in one; add-survey leaves old data unchanged;
bands outside a model's wavelength range are skipped as now; TRAIN_01 stays frozen (copy a dataset, or use a new one).
Size: each extra survey adds rows; estimate before running.

## H. Docstrings, type hints and code style (user request 2026-12-05; after ML_API_PLAN phase 6)

Status: DONE 2026-12-05 on branch `code-style` (commits a-d plus docs). Differences from the plan below:
- "byte-identical" was not possible: FITS headers hold the creation time (DSCREATE, RUN_DATE), so two runs of the
  same code already differ in bytes. Checked instead: every table value is the same (scratchpad `same.py`).
- ruff's ANN rules were not used; `tests/test_code_style.py` checks docstrings and hints on the API-page items.
- ruff ignores D401 (first word a verb: the plain-language summaries often start with a noun) and D105 (special
  methods); D102 is off for transforms.py and targets.py (`__call__`/`setup` documented once on the base class).
- mypy skipped (ignore_errors) elynx.cli, augment, plotting, rates, surveys.{decam,euclid,jwst,rubin,ztf,__init__} and
  models.redback_lib. Done in issue #43 (PR #45, 2026-12-10): all checked, and fully typed (mypy
  disallow_untyped_defs for these modules); rates, plotting and the survey builders added to docs/api.rst.
  113 private helpers in other modules still have no hints (mypy --disallow-untyped-defs lists them).
- CLI command docstrings are the --help text, so they stay short (no numpy sections).

Goal: every user-facing function, class and method has a numpy-style docstring and type hints, and all code follows
PEP 8, checked by tools so it stays that way.

1. Tool: ruff, from conda-forge, into ./env. Dry run first: stop and report if any other package would change.
   - `ruff format` (formats like black) and `ruff check` (PEP 8 rules E/W, unused names F, import order I, docstrings D).
   - Settings in `pyproject.toml` (and the same in `packages/elynx_data/pyproject.toml`).
   - Covers `src/elynx`, `packages/elynx_data`, `tests` and `scripts`. Leaves out `env/`, `output/`, `data/` and
     `docs/_build/`.
2. Line length: 99 (decided by the user, 2026-12-05). The code now uses up to 120, so many lines get rewrapped;
   this has no effect on how the code runs. Docstrings and comments wrap at 99 as well.
3. Docstrings in numpy style (Parameters, Returns, Raises, and Examples where short) for:
   - everything in `elynx_data.__all__`, its public modules and their public methods;
   - the elynx functions behind CLI commands, and the public API listed in `docs/api.rst`.
   Private helpers (leading `_`) and tests keep short one-line docstrings. Enforced with ruff's `D` rules
   (`convention = "numpy"`) on public modules only.
   Sphinx gets `sphinx.ext.napoleon`, so the API page shows the sections. The docs must build without warnings.
   Keep the plain-language rule: the words stay simple; only the layout changes.
3b. Type hints (user request 2026-12-05) on the parameters and return values of the same user-facing functions and
   methods, and on public class attributes.
   - Modern style: `list[str]`, `X | None`, `np.ndarray`, `torch.Tensor`, `pd.DataFrame`; `from __future__ import
     annotations` in every module (most already have it), so the hints cost nothing when the code runs.
   - Checked with mypy from conda-forge (dry run first, as for ruff). Run it on `elynx_data` and on the public parts
     of `elynx`. Libraries without type information (LightCurveLynx, sncosmo, redback) are told to mypy as
     untyped instead of being worked around in the code.
   - ruff's `ANN` rules on public functions catch missing hints.
   - The types in the docstrings must agree with the hints. `sphinx_autodoc_typehints` (already used) shows the hints
     on the API page.
   - Hints change nothing at run time. The checks in item 4 (same results before and after) still apply.
4. Safety: style changes must not change results.
   - The full test suites pass before and after (simulator, `elynx_data`, and `-m slow`).
   - A seeded run gives byte-identical files before and after, as for earlier refactors.
   - The TRAIN_02/03 rebuild checks are unchanged.
   - Only ruff's safe fixes are applied automatically. Anything else is fixed by hand and reviewed.
   - No changes while a simulation run is going (standing rule).
5. Commits on one branch and PR, kept apart so review is easy:
   - (a) settings plus `ruff format` only (mechanical, listed in `.git-blame-ignore-revs` so `git blame` skips it);
   - (b) `ruff check` fixes;
   - (c) docstrings;
   - (d) type hints, plus mypy settings.
6. Keeping it: a short "Code style" section in `docs/installation.md` and the READMEs (`ruff format`,
   `ruff check`, `mypy`), and tests that run `ruff check` and `mypy` when they are installed.
Effort: about 1 day for formatting and checks, 1-2 days for docstrings and 1 day for type hints (about 150 public
functions and methods).

## I. SELDON compatibility (issue #10, user request 2026-12-08)

Status: DONE, merged in PR #11 (2026-12-08). Plan and checks: `.claude/SELDON_PLAN.md`.
- `scripts/to_seldon_parquet.py`: Parquet file SELDON's `FlexibleLightCurveDataLoader(mode="parquet")` reads.
- `elynx_data.seldon.SeldonDataModule`: drop-in data module with SELDON's batch format.
Possible later steps: a test with SELDON's own loader once it is installable; a ready-made `column_map` for our
broad classes; follow changes to SELDON's batch format (checked against commit 4d4b907).

Status J (2026-12-08): SHELVED by the user ("Let's shelf this for now", PR #17 closed). The plan is on the closed PR's
branch history (PR #17, commit 124b8c8), not on master.

## K. Host-galaxy images (issue #20, user request 2026-12-09)

Status: images BUILT (PR #21, 2026-12-09): add-host-images, renderer, loader, split, TRAIN_03 done.
Class-specific placement for new datasets NOT started. Plan and results: `.claude/HOST_IMAGES_PLAN.md`.
- Real COSMOS HST (F814W) stamps of each object's actual host galaxy via GalSim, Sérsic model fallback,
  re-blurred to each survey card's PSF, pixel size and depth; rendered on the fly in `elynx_data`.
- Existing datasets: images added without changing stored values (galaxy rotated to fit the stored offset).
- New datasets: class-specific transient placement (TDE nuclear, KN far out/hostless, LGRB/SLSN on the
  brightest regions, Ia on the old stars) and host choice (dwarfs for SLSN/LGRB/FBOT, E+A for TDE).

## Dataset recipes (#108): recording (PR #109) and `elynx rebuild` (second PR) done
A_RECIPE.yaml in every dataset: an ordered list of the steps that made it (generate/resume, add-survey,
subset, host images, real host images), each with everything needed to repeat it (resolved run settings, class
and survey YAML text, seeds, code and package versions, checksums of input data files). `elynx rebuild` replays
it. Existing datasets get a recipe reconstructed from A_DATASET.json + git (marked reconstructed).
