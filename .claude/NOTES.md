# Progress notes (Claude working log)

See PLAN.md for the approved plan.  This file records decisions, substitutions and status.

## 2026-12-25: T14 real ZTF transients (issue #143)

- BTS catalogue (subsample=trans, peak <= 19, purity + quality): 7,171 objects; ALeRCE light curves fetched in
  ~5.5 h at 1 s pause, 0 failures, 32 MB in `<data>/ztf_bts/`. 7,149 have an elynx class.
- ELYNX_ZTFBTS_dev (configs/runs/ztf_bts_dev.yaml): 600/class, ZTF only, 5 h CPU, 1.7 GB; 17,906 of 29,407
  objects pass the 19 mag cut. First try crashed on ILRT (z_obs < 0 from peculiar velocity): fixed by flipping
  the velocity's sign for those objects only.
- First T14 runs were misleading: (1) sim scored over 13 classes, real over 8 -> now `min_real: 20` restricts
  both; (2) sim non-detections had noisy fluxes, real ones 0 -> sim made alert-like (flux 0 unless detected).
  Final: ztf_sim 0.34 -> 0.23, real_wo_ztf 0.27 -> 0.25, randomized 0.30 -> 0.26 (sim -> real).

## 2026-12-25: infrared tail vs JWST spectra; late-phase shape (issue #124)

- Data: `<data>/jwst_sn_spectra/` (27 NIRSpec x1d files from MAST, 8.4 MB): SN 2021aefx (prism; +273, +390,
  +778, +1042, +1170 d), SN 2022acko (+49, +369), SN 2023ixf (+34, +253, +374, +601, +724, +1067), SN 2024ggi
  (+55, +286, +386); G235M + G395M for the Type IIs. Days after explosion (EXPLOSION in the build script).
- Early Type II (33-55 d): f_nu ~ lambda^-1.2 matches F356W/F444W to ~0.05 mag (index 1.15-1.35 per band/SN).
  User OK'd index 1.2 for the training run file (2026-12-25, #124).
- Late shape: medians of the 240-400 d epochs, 2.0-5.1 micron, 1 at 2 micron. Leave-one-out on Type II: mean
  |real - model| past 2.5 micron 1.3 mag (tail only) -> 0.6 mag (with shape), 30 band/epoch comparisons;
  SN-to-SN scatter ~0.5 mag. SN Ia: only 2021aefx, in-sample within 0.2 mag.
- Small run (100/class, Rubin + JWST, shape on vs off, same seed): only JWST late points change (about a quarter
  of them, up to 2 mag); SNIIn-MOSFIT and all Rubin points identical; SNIa-Lensed gets it too.
- Pierel 2018 (user, PR #193, 2026-12-25: "Replace and do it in this PR"; Ib/c with the Type II shape: "Yes"):
  SNII-P18 (24 II-P, gentype 135) and SNIbc-P18 (7 Ib + 8 Ic, gentype 126) replace SNII-s11 / SNIbc-s11, which
  are `retired: true` (not in transients/all; hash unchanged so add-survey on TRAIN_03_dev still works).
  Templates cached in `<data>/cache/sncosmo/models/pierel/`. 100/class test (Rubin+JWST+Roman, z 0.02-0.3):
  JWST points mostly from the tail 0.67 (s11) -> 0.40 (P18); LSST detections SNII 2967 -> 2163, SNIbc 2152 ->
  1803 (same normalize, different colours).

## 2026-12-23: T11 with T8's network (issue #163)

- `elynx bench survey-model-transfer-nn` (report `T11nn`), JWST + Roman, 7 families, 3 seeds: 2 h on the main
  machine (unit elynx-night-t11nn, 8 GB GPU). Output in `benchmarks/train03dev/T11nn`.
- The network's reference (real surveys except X) is weak on JWST/Roman (recall 0.13/0.17), so drops and
  interaction mean little; compare t11 cells directly. Roman others_bacc_t11 0.65 (trees 0.37).
- ELAsTiCC not included: would need its own export.

## 2026-12-11: HATS export and Zenodo packaging trial on TRAIN_01 (issue #39, PR #53)

Main machine, night window, TRAIN_01 only read (outputs in `output/exports/`).
- `elynx export-hats` (4 workers, 5 GB each): 6.6 min, 2.4 GB peak in the main process;
  `objects` 73 MB (12 partitions), `sources` 4.6 GB (277 partitions). All 210,000 objects; a
  3-degree cone search with `join_nested` takes 3 s and returns 531 objects of all 21 classes;
  one light curve per class is identical to the Parquet original.
- Found and fixed: `hats_cols_default` made `open_catalog` load only SNID, RA, DEC and CLASS,
  so light curves had no fluxes. Removed; every column loads by default (test added).
- Found and fixed: the Zenodo README read a whole `parquet/` folder with one `read_parquet`,
  which mixes HEAD, PHOT and TRUEGRID files; it now reads one kind at a time.
- `elynx package-zenodo` (Parquet only, 4 jobs): 3.1 min, 120 MB memory, 20.4 GB, 30 files
  (21 class archives); `sha256sum -c SHA256SUMS` passes. Dry run of TRAIN_03 with sets A and B:
  100.5 GB in 49 files, over Zenodo's 50 GB (warned), so ask Zenodo for more space first.

## 2026-12-11: Swift UVOT follow-up checks (issue #22, PR #54)

Main machine (daytime use allowed by the user until 17:00), separate worktrees, outputs in the scratchpad.
- Seeded run (SNIa-SALT3 + TDE, 30 each, rubin + ztf + jwst, seed 7) on master and on this branch:
  all values identical in 12 files (only the ELYNXGIT header differs). JWST follow-up unchanged.
- Trial (rubin + swift, z < 0.1, 60 per class, seed 11): followed up 6/60 TDE (median z 0.037),
  2/60 SNIIP-Nugent (0.023), 26/60 SNIa-SALT3 (0.063); about 20.5 visits each. TDE: S/N > 5 in
  85-96% of UV points; SNIIP: UV points all non-detections (faint in the UV); SNIa-SALT3: U, B and
  V only (SALT has no UV). No saturated points.
- UV coverage at z = 0.02 (first template): no UVW2/UVM2/UVW1 for SNIa-SALT2, SNIa-SALT3,
  SNIa-Lensed, SNIa-BayeSN, SNIb-/SNIc-/SNII-Templates; KN_K17 not checked (over 3 GB to build).

## Environment
- conda env at `./env` (python 3.12, lightcurvelynx 0.8.5 from conda-forge, since 2026-12-19; 0.8.4 from 2026-12-14; 0.8.3 from 2026-12-09, before that 0.8.1). `environment.yml` in repo.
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
- [x] V19 (+HostXT) classes (SNDATA_ROOT); KN_B19 from POSSIS grid supplied by user (Google Drive)
- [x] docs (Sphinx), READMEs
- [x] 100/class test run: output/ELYNX_TEST_100 (21 classes, 2100 objects, 498 MB, ~45 min)
- [ ] user decision on trigger definition (Roman triggers ~99%, LSST ~20%)
- [ ] final 10k run (after user OK) -> NVMe, budget 250 GB (user, 2026-12-01)

## Test-run measurements (2026-12-01)
- ~237 KB/object (TRUEGRID 2/3); 21 x 10k -> ~50-60 GB with fits+parquet.
- Throughput ~1000 accepted objects/min (16 workers) for SALT3/templates; library loads 1-15 min (KN_K17 slowest).
- Est. final run time ~4-6 h.

## 2026-12-01 Final run PAUSED (user request)
- Run started at commit in $ELYNX_OUTPUT_DIR/ELYNX_GIT_COMMIT.txt; stopped after SNII-NMF.
- Complete (8/21): CART, ILOT, KN_B19, KN_K17, PISN, SLSN-I, SNII+HostXT_V19, SNII-NMF (17 GB). Empty SNII-Templates folder removed.
- Added `--resume` (skips classes whose README exists, consumes identical seed draws / SNID ranges, deletes partial class folders).
- Resume command:
  (time ./env/bin/elynx generate --config configs/runs/final_10k.yaml --resume) >> output/final_10k_run.log 2>&1

## 2026-12-01 23:26 ELYNX_TRAIN_01 COMPLETE
- 21 classes x 10,000 = 210,000 objects, 1,644,350 simulated; 36 GB on NVMe.
- First segment (8 classes) at commit in ELYNX_GIT_COMMIT.txt, resumed segment at 4e67972 (--resume, identical seeds).
- Resumed segment wall time 3h08m (13 classes). Efficiencies 0.04 (KN_K17) - 0.48 (PISN); see A_MODEL_SUMMARY.TXT.

## 2026-12-01/02 overnight: future features implemented (user away 11 h, "choose reasonable options, keep them configurable")
Commit 2dd09c0 (+ docs commit).  Implemented FUTURE_FEATURES.md E0-E3; E4 (redback) and E5 (D items) NOT yet.
Choices made autonomously (all configurable, documented in docs/*.md):
- --output-dir required (CLI); genversion defaults to dir name. Modes create/overwrite/append/resume; --force-append.
  Provenance: A_DATASET.json, A_HISTORY.TXT, SIM_RUN_ID, FITS/parquet keys, README APPEND block, summary RUN_ID/RUN_DATE/APPENDED.
- Seeds now per (seed, class) hash -> TRAIN_01 not bit-reproducible with new code (noted in final_10k.yaml).
- SNID blocks stored in A_DATASET.json (10M per class).
- Rates from ELAsTiCC2 DNDZ; PISN approximated by MD14 x 6.6e-10 (PLK12 not implemented); TDE R0 10^(-5z/6).
  Ia rate POWERLAW2 extended past z=3 (last term continues).
- Rate groups: SNIa-normal = SALT3+SALT2+BayeSN+Hsiao share Ia rate equally; SNIa-91bg + Nugent 91bg share.
  Nugent CC variants carry full subtype rate (ELAsTiCC convention for model variants), IIP 0.25 / IIL 0.075 of CC_S15 (sum = V19 II 0.325).
- class_sizes: rate mode, n_total 200000, min 100, pilot_n 3000 (cache data/derived/pilot_cache.json).
- Euclid: location-free tiers wide(single visit, 2000 sub-fields)/deep(EDF, 55 d cadence)/none; wide weight 0.45.
  Depths VIS 25.9, Y 24.3, J 24.5, H 24.4 per visit (approx).
- JWST: follow-up of 100% LSST-triggered objects (fraction configurable), delays 7/21/45/90/180 d (+U(0,3)),
  F115W-F444W 1 ks; all 8 NIRCam wide bands on TRUEGRID. Truth-only configs euclid_truth/jwst_truth/miri_truth.
- New classes (GENTYPE 110-150): SNIa-SALT2, SNIa-BayeSN, SNIa-Hsiao, SNIa-91T-Nugent, SNIa-91bg-Nugent, SNIbc-Nugent,
  SNIcBL-Nugent, SNIIP/IIL/IIn-Nugent, SNIa-Lensed. Whalen sncosmo models are Pop III CCSNe (not PISN) -> not used.
  snana-* sncosmo templates ~ duplicates of PLAsTiCC Templates -> not added (kind supports them).
- BayeSN: cached + vectorised Hsiao spline (identical numerics, 0.9 s -> 0.013 s per band eval).
- BayeSN/Hsiao MB -19.6 to match median SALT3 population brightness.

## 2026-12-02 pre-TRAIN_02 checks
- Pilot yields showed SNIa-BayeSN eff 0.40 vs 0.145 for SALT2/3 (same rate group). Cause: LCLynx BayesnModel
  maxphase = 85 but M20 W-spline knots end at +40; spline extrapolation diverges in the blue (1e44 nJy),
  so z~1-2 objects triggered on late-time garbage. Fix: model.phase_range (default [-10, 40]) + class
  time_extrapolation (new option before_mag_per_day=0.3, after 0.025). After fix eff 0.093, fixed-z trigger
  fractions match SALT3/SALT2/Hsiao/91T (z=0.2: ~0.7, 0.5: ~0.4, 0.8: ~0.15, 1.1: 0).
- zmax cache key now includes a hash of the class config (stale zmax after model edits was possible).
- TRAIN_02 sizes (n_total 200000, min 100): see output/train_02_yields2.log. Est. ~30 h, ~63 GB.

## 2026-12-02 TRAIN_02 done; add-survey + DECam
- ELYNX_TRAIN_02 finished: 199,992 objects / 32 classes (KN_K17 94/100: hit max_attempt_factor), 4.26M simulated,
  13.0 h wall (16 jobs), 50 GB. Commit c578d89 (output/train_02_commit.txt), log output/train_02_run.log.
- New `elynx add-survey` (src/elynx/augment.py): rebuild state from HEAD SIM_* (verified exact: rel. err 0),
  new survey per-object seeds SeedSequence([seed, crc32(class), crc32("addsurvey:"+LABEL), SNID]); idempotent per
  chunk; provenance ADDSURV/ADDED_SURVEYS; A_DATASET added_surveys; new datasets store config + class_hashes.
- Refactor (verified identical output on a seeded batch): simulate.followup_observations, truth_grid_rows,
  io.write_frames (write_chunk byte-equivalent tables).
- DECam (synthetic DES): 10 SN fields (8 shallow / 2 deep, griz ~7 d, 5 seasons) + DES Wide (grizY, ~10 epochs/band,
  6 seasons), location free; default weights by area (SN 0.17%, Wide 12%). Choices: realistic weights for TRAIN_02
  (tier_weights override available); decam added to default.yaml surveys for future datasets.
- BUG found by add-survey verification: KN_B19 POSSIS param `T0` (temperature) overwrote HEAD SIM_T0 (explosion
  time) in TRAIN_01 and TRAIN_02 (only class affected; light curves and SIM_PEAKMJD fine). Fixed for new runs
  (simulate.param_column -> SIM_PAR_<name>); add-survey recovers t0 = SIM_PEAKMJD - ppb*(1+z) (verified exact).
  Existing datasets NOT patched (TRAIN_01 frozen; promise of unchanged values) -- documented in limitations.md.

## TRAIN_03 (2026-12-03)
- Finished 2026-12-03 12:59 CST, commit 608a269, 40 classes, 200002 objects, 55 GB (total output folder 147 GB of 250).
- Checked: FITS and parquet HEAD counts match the requested sizes, SNIDs unique, every object has NDET_LSST >= 2, gzip files intact.
- NaN bug (also in TRAIN_02): 270 Roman PHOT rows (SALT2 241, SALT3 20, SNIb+HostXT 6, SNIa-Lensed 2, SNIc+HostXT 1) have NaN
  FLUXCAL and FLUXCALERR where SIM_FLUXCAL_TRUE is negative (likely a negative Poisson variance). TRAIN_02 has at least 300 such rows
  (only these five classes were looked at). Code fixed and rows removed from TRAIN_03 on 2026-12-03 (8164e1d); TRAIN_01/02 untouched.
- Open: SNIIb-ShockCooling may double count the SNIIb rate.

- 2026-12-03: version 0.1.0 tagged (v0.1.0). Version set only in src/elynx/__init__.py; update CHANGELOG.md and docs/known_bugs.md with every change.

## Trial DEV_TRAINING vs TRAIN_03 (2026-12-03)
- Trial: configs/runs/training.yaml, --n 100, 40 classes, 4000 objects, 1.1 GB (272 kB/obj vs 295 for TRAIN_03), 0 NaN.
- Guess class from (n points, span), 25-NN, 100 per class, 5-fold: TRAIN_03 14.5%, trial 2.7% (chance 2.5%).
  Per-survey point counts: 14.9% vs 6.6% (some survey-mix signal remains). Script: scratchpad cmp.py (not kept).
- Reported z exactly equal to true z: 29.7% -> 0.2%. >=2 ZTF detections: 2% -> 18%. Median true z 0.44 -> 0.22 (mixture).
- Speed: trial 11.7 simulated per kept object (TRAIN_03 23.5); ~1-2 min per class at n=100 (startup-dominated);
  KN_K17 15.6 min, SNIax 6.7 min.
- 0.2.1: run_class keeps batches in submission order. Checked jobs 1/4/16 identical (3 classes, n=40) and kill + --resume.
- 0.3.0 (2026-12-04): PHOT `EXPTIME` [s] from obstable "exptime" (all 7 surveys have it). Decided by the dataset, not the config:
  A_DATASET.json `phot_columns` (new datasets ["EXPTIME"], missing = old = none); add-survey follows each chunk's columns.
- elynx_data phase 1 (2026-12-04): packages/elynx_data (own pyproject, pip -e --no-deps). Opening TRAIN_01-03 + template split: 5 s, 0.6 GB.
  Bug caught by tests: template numbers become floats (7.0) when datasets are joined -> normalised to integers before grouping.
  TRAIN_03 template split: 20 models split by template, 20 fall back to random (<20 templates: Nugent, Hsiao, SALT, BayeSN, some V19).
- 2026-12-04: installed pytorch 2.15.0 (cuda134 build, cuda-version 13.5) + safetensors 0.8.0 with mamba, pinned libblas to OpenBLAS
  (otherwise MKL). Changed: _openmp_mutex gnu->kmp_llvm, libopenblas pthreads->openmp build. env 2.6 -> 7.5 GB.
  Check: seeded 3-class run identical before/after (9 files exact); TRAIN_02/03 rebuild check unchanged; all tests pass.
  conda.anaconda.org timed out on 3 big files (cublas, cusolver, magma): fetched one at a time with curl into the mamba pkgs cache.
  GPU not usable until reboot (NVIDIA kernel module 580.178 vs library 580.196). RTX 50-series card (device 2c05).
- elynx_data phase 2 (2026-12-04): Prepare/export/reader/shortcut_check + survey cards.
  Export was hours on TRAIN_03: _Stats re-summed its sample lengths on every add (quadratic). Its percentiles also leaned
  to the last values added (old samples thinned again and again). Now reservoir sampling with a running count; test added.
  TRAIN_03 export (template split, flux/err/band/detected, photoz + host mags): 200,002 objects, 39.6M points, 162 s,
  3.9 GB peak, 582 MB. Shortcut balanced accuracy (chance 0.091): length 0.04, span 0.07, length+span 0.15,
  bands+surveys 0.15, all 0.17. DEV_TRAINING trial: 0.10-0.13 vs chance 0.083.
  Cards: `elynx survey-cards` (5 s, all 7). Depth from the noise model (f = 5 err(f)) matches the schedule's maglim to
  <0.001 mag (ZTF, DECam). Roman curve file is effective area [m^2] -> divided by 4.37 m^2. ZTF/DECam curves peak
  0.85-0.98 (likely filter only); LSST/Roman are full system: compare curve shapes, not heights.
  JWST uses 0.031"/pix for every band in the simulation (real LW: 0.063"). Euclid PSF_SIG1 is in native pixels (0.1/0.3").
  simulate.obs_noise_columns: moved code only; seeded run (training.yaml, 2 classes, n=30) 6/6 files identical.
- 2026-12-04 (user request): machine-specific paths removed from all tracked files. New ELYNX_OUTPUT_DIR (default
  output/), `elynx paths`, Catalog.open by name. On this machine ELYNX_OUTPUT_DIR is stored in ./env (conda env config
  vars): active after `conda activate ./env`. For env/bin/python without activation, pass it by hand for `pytest -m slow`.
  Old commits on GitHub still contain the paths; history is NOT rewritten (user: never rewrite unless asked).
- elynx_data phase 3 (2026-12-05, branch elynx-data-phase3, PR): loaders, balancing, targets, leave_out, encodings.
  GPU works after the driver update (RTX 5070 Ti, 16 GB; torch.cuda OK). Export TRAIN_03_cards (template split, band
  features): 186 s, 1.2 GB. Loader speed (256/batch): mmap 20k obj/s, in memory 48k, GPU 250k, bucketed 54k.
  Padded random batches are 93% padding (99.9th pct length 5,700, max 11,886 after the window) -> use max_points+bucket.
  Workers do not help padded batches (shared-memory copies of large padded tensors).
  Bug caught by tests: max_points batching looked up lengths by epoch position instead of object.
  Tiny model, 6 min GPU, 1 GB: balanced acc 0.92 (chance 0.083). Probes: no flux 0.78 (errors carry flux), no flux+host
  0.72, times+bands only 0.36, times only 0.14 -> class leaks through when/which bands (kNN shortcut check said 0.17).
  Not explained yet; in docs/limitations.md. Leave-out: DECam unseen 0.15 (chance 0.10), ZTF unseen 0.10 (0.083).
- elynx_data phase 4 (2026-12-05, branch elynx-data-phase4): Parquet export: TRAIN_03 609 MB (zstd) vs 1.2 GB safetensors,
  same loader speed (28k obj/s bucketed, no workers), 1 s to open (read into memory; not shared by spawn workers).
  Multi-rank: mp.spawn + gloo file init, 2 and 3 ranks, DDP weights equal. Uneven batch counts are evened out by
  repeating the first batches (as DistributedSampler). Sphinx needed module docstrings fixed (literal blocks).
  Version: elynx 0.4.0 (plan said "0.3.0", written before 0.3.0 was used for EXPTIME). Tag after the PR is merged.
- elynx_data phase 5 (2026-12-05, branch elynx-data-phase5): noiseless + host targets, transforms.
  TRAIN_03 export with noiseless (observed bands, 1 day, -30..100) + host: 314 s, 6.0 GB peak, 2.5 GB.
  Noiseless curve vs PHOT SIM_FLUXCAL_TRUE at obs times: agree in TRAIN_01/02/03 (slow test; <1% of points off by
  >5% of peak, from the 0.5-day grid). Early-time tiny model (Truncate 0-30 d, 6 min GPU): balanced acc 5 d 0.52,
  10 d 0.65, 20 d 0.77, 30 d 0.82, whole window 0.36 (never trained on long curves).
  Test-data bug caught: the two fake datasets share SNIDs, so per-object start times must be keyed by dataset too.
  Parquet cannot hold a fixed-size list of size 0 (export with no object inputs): stored as empty lists.
- elynx_data phase 6 (2026-12-05, branch elynx-data-phase6): views, JEPA masks, more augmentations, recipes.
  Speed on TRAIN_03 (max_points 65536, bucket): no views 25k obj/s; 8 views 4 workers 8.3k, GPU 13.4k (was 7.9k
  before vectorizing band/survey choice); recipes.jepa on GPU 11.8k; GPU peak 1.1 GB.
  A view starts from the base's visible points (the base's hidden points stay in the base).
  PR #3 was merged before the plan-H commit was pushed: cherry-picked onto this branch (no history rewrite).
  User decision 2026-12-05: line length 99 for plan H.
- Plan H, code style (2026-12-05, branch code-style): commits (a) ruff format, (b) ruff check fixes,
  (c) numpy docstrings, (d) type hints + mypy. Tools in ./env: ruff 0.17.6, mypy 2.4.1, pandas-stubs, types-pyyaml.
  Result check: FITS headers hold creation times, so runs are never byte-identical; compared every table value of a
  seeded run instead (SNIa-SALT3 + TDE, n 30, seed 7): same after each step. CLI help unchanged except 2 lines.
  mypy found a wrong docstring (targets return NumPy arrays, not tensors) and an undeclared attribute
  (TemplateLibrary.raw_flux_scale, set but never read). `tests/test_code_style.py` keeps it all in place.
- Plan G, made-up surveys, part A (2026-12-06, branch madeup-surveys): plan in .claude/MADEUP_SURVEYS_PLAN.md.
  User decisions: dataset (TRAIN_03 vs new TRAIN_04) after a 2-class pilot; TRUEGRID off for made-up bands; keep docs
  current with every change. Built: surveys/custom.py (builder custom, CustomObsTable: rows with maglim -> sky from it,
  rows with an explicit sky_mag -> depth from it), madeup.py (make-surveys, check_survey, expected_rows), cards for
  made-up surveys (made_up_info), A_SURVEYS/ + A_CARDS/ in datasets, made-up surveys excluded from trigger "any".
  Checks: LSST values -> published depths within 0.07 mag (zp/s 26.4-28.5 as LSST); DECam copy (SVO curves + visit
  table) and ZTF copy (obs log, spatial) give identical noise columns, flux errors, passbands and coverage.
  ZTF quirk: Passband.from_sncosmo ignores delta_wave (always 5 A, no trim): known_bugs, not changed.
  add-survey of 2 drawn surveys on a 80-object test set: 344 old columns identical (FITS + Parquet).
  Size: 111 bytes per PHOT row (FITS+Parquet, TRAIN_03; TRUEGRID is 42 of its 55 GB). 12 drawn surveys (seed 1)
  ~470 rows/object -> ~10 GB per 200k objects; estimate (600-day window) is rough, pilot measures it.
  Seeing was first drawn per band (PSF jumping 2.4"/1.2" within a survey): now one draw per survey.

- Second development machine (2026-12-06): from now on work runs on "babybunny" (i3-6100 2 cores/4 threads, 15 GB RAM,
  RTX 2080 8 GB, hard disk), limits 2 jobs / 7 GB / 4 GB GPU; the main machine stays set up and may be used again.
  Env built from an exact export of the main env (all versions equal); data/ copied (13 GB, dustmapsrc path fixed).
  Checks on babybunny: 111 + 80 fast tests pass; seeded run (training.yaml, SNIa-SALT3 + TDE, n 30, seed 7,
  --jobs 2) has the same values in all 12 files as the main machine's (--jobs 4). TDE: 1.7 min vs 1.2 min.
  Workflow: edit/test/run on babybunny; the main repo has remote "babybunny" to fetch branches, push and open PRs
  (gh is logged in only there). Results in these notes say which machine made them.
- Plan G part B + pilot (2026-12-06, babybunny, branch madeup-surveys-data): elynx_data made-up survey support (cards
  from datasets, bool survey sets, survey_groups, split_surveys, cross_survey). Pilot numbers and score in
  .claude/MADEUP_SURVEYS_PLAN.md. add-survey memory: one chunk + all new rows + TRUEGRID per job, ~4 GB with 40
  surveys; use --jobs 1 on babybunny. TRAIN_03 copied to babybunny (elynx_output/ELYNX_TRAIN_03) for the set A run;
  the main machine's copy on the NVMe is unchanged (it will lack set A unless copied back).

- Set A on TRAIN_03 (2026-12-06/07): babybunny run (master cc749a4, --jobs 1) from 17:07; main machine night run
  (elynx-night-t03A, --jobs 6, 30 GB) from 22:03. First 23 classes on the main machine at cc749a4; CART and
  FBOT-Magnetar match babybunny value for value. At SNIa-BayeSN the run stopped: F99 host dust failed for MUA015 b4
  (1228-24181 A) below 1000 A rest. Fix (branch fix-bayesn-dust, d7d4c31): BayeSN flux 0 outside its Hsiao template's
  1000-25000 A (the spline also diverges past 25000 A); 400 existing BayeSN objects / 11,724 TRUEGRID rows rebuild
  exactly. Remaining classes (SNIa-BayeSN onward, alphabetical) on the main machine at d7d4c31.
  Main machine finished 2026-12-07 02:52 (resumed run 00:33-02:52; 8 h CPU in all): all 40 classes, 199,852
  objects with set A data, 466,351,420 new rows. TRAIN_03 58.9 -> 117.9 GB (+59.0 GB); NVMe datasets 222 GB.
  SNIIn+HostXT_V19 chunks 1 and 14 (HEAD + PHOT) also match babybunny value for value. The babybunny run (old code)
  was stopped at 02:5x after 12 classes; the finished NVMe TRAIN_03 was then synced to babybunny (rsync -c --delete).
- Set A follow-up (2026-12-07, branch set-a-train03, made on babybunny; export + score on the main machine, which
  the user freed until 2026-12-10 05:20): export TRAIN_03_A on both machines (same counts: 159,967 / 20,017 /
  20,018 objects, 160 M points); all-class cross-survey score in .claude/MADEUP_SURVEYS_PLAN.md. Catalog.open now
  builds DATASET/MODEL with one concat (pandas warned about a fragmented frame with set A's ~200 HEAD columns).
- SELDON compatibility (2026-12-08, issue #10, draft PR #11, main machine during the user's free period): converter
  script + SeldonDataModule; checked against SELDON's own code (details in .claude/SELDON_PLAN.md). Rule from the
  issue: on PR #11 only read/respond to comments by Rodot-.
- Tutorials (2026-12-08, issue #18, main machine): docs/tutorials/*.ipynb, stored with outputs (myst-nb,
  nb_execution_mode off). To regenerate: delete $ELYNX_OUTPUT_DIR/ELYNX_TUTORIAL and exports/ELYNX_TUTORIAL, then run
  all five in order (tutorial 5 adds made-up surveys to the dataset, so reruns of 1-3 after 5 show them too).
  The notebooks were written with a builder script in the scratchpad (not kept); edit the notebooks directly now.
- Host images (2026-12-09, issue #20, draft PR #21, main machine during the free period): GalSim 2.8.5 + COSMOS 25.2
  sample in data/galsim_cosmos on both machines. `elynx add-host-images` on NVMe TRAIN_03 (14 jobs, 4 min, 3.9 GB),
  HOSTIMG + A_DATASET.json + A_HISTORY.TXT rsynced to babybunny (checksums match). Only 27% of hosts are in the HST
  sample (random subsample) -> look-alikes for the rest (details in .claude/HOST_IMAGES_PLAN.md "Progress").
  Rule from the issue/PR: only read/respond to Rodot- content.

- Set B on TRAIN_03 (2026-12-10, issue #26, PR #46): 40 surveys from recipe set_b, seed 2 (configs/surveys/madeup/B;
  estimate 64 GB). babybunny run (--jobs 1, 7 GB) was OOM-killed at SLSN-I (one chunk, 7G peak); restarted one class
  at a time, SLSN-I skipped there. That exposed a bug: add-survey --class marked the surveys as added to the whole
  dataset (fixed in fd7cfa4: run stays "partial" until every class is done). babybunny's A_DATASET.json was repaired
  by hand (backup A_DATASET.json.before_setB_repair; run 3 reopened with classes_done [CART]; MUB removed from
  fingerprint/added_surveys). The main machine's NVMe copy runs all classes at night (30 GB); then copy to babybunny.

- Set B finished and scored (2026-12-11, issue #26, PR #46). NVMe TRAIN_03: all 40 classes in one night run
  (5 jobs, 30 GB, 22:33-02:57), every class's TRUEGRID rebuild exact; 365,074,404 new rows, TRAIN_03 now 178.5 GB.
  Main vs babybunny: CART compared value for value (identical); hashes of the other finished babybunny classes
  being compared. Export output/exports/TRAIN_03_AB (sets A+B, cards incl. skew_robust): 12 min, 6.3 GB, 3.4 GB.
  Score (scratchpad xsurvey_ab.py, TinyModel width 96, 10 min, survey split 0.6/0.2/0.2 seed 0 of the made-up
  surveys; A-only = only MUA surveys split): unseen made-up 0.311 -> 0.610, real 0.206 -> 0.233 (table in
  docs/roadmap.md). The user allowed daytime use of the main machine on 2026-12-11 until 17:00.

## 2026-12-12: per-class host models (issues #61, #29; PR #63)

- Code: `elynx.hosts` (host_model_weights, mannucci_metallicity, garn_best_attenuation, hst_half_light_radius,
  light_fraction_radius), `elynx.simulate` (host_model_for, apply_host_effects; hosts drawn first only with
  mass_step / dust_mass). Off unless `hosts.class_models: true`; on in configs/runs/training.yaml.
- `_class_hash` now ignores `host_model`: without that, adding the section changed every class hash, so the
  cached zmax was recomputed (seeded runs differed from master) and add-survey would have refused TRAIN_01-03.
  After the fix a seeded run (SNIa-SALT3, SNII-Templates, TDE, KN_B19; 30 each, seed 7) matched master in all 12 files.
- SCOTCH's weights on raw COSMOS2020 (mostly dwarfs) gave too-small hosts: SN II median log M 8.1 with
  M^0.16 alone, TDE 8.8 and 72% passive with exp(-log SFR). Fixed: core-collapse base = SFR (x SCOTCH's mass
  power and cut), TDE base = mass. Trial (babybunny, 10 classes x 100, seed 12): see docs/hosts.md table.
- HostXT_V19 classes have host dust inside the templates (no host_dust section) -> no dust_mass; a test checks.
- Hostless: DDLR > 4 in the placement (Hubble) radius, as SCOTCH; 0-3% per class in the trial.

## 2026-12-11: atmosphere for made-up ground surveys (issue #55, PR #56)

- `elynx.atmosphere`: Rubin `atmos_10.dat` (optical, T**airmass) + Gemini ATRAN Cerro Pachon (2.3/4.3/7.6/10 mm,
  airmass 1/1.5/2; log T linear in airmass, linear in water), blended 9500-10500 A, 0 beyond 5.6 um. Files from
  `scripts/fetch_atmosphere.py` (Gemini rebinned to 5 A; 1.8 MB) in `data/passbands/atmosphere/` on the main machine;
  babybunny needs the script run once.
- Survey key `atmosphere: {airmass, pwv_mm}`; no key / none = no atmosphere (sets A and B). Recipes: `atmosphere:
  default` or ranges; drawn from SeedSequence([seed, index, attempt, 55]) so nothing else changes.
- Curves that already include an atmosphere: `lsst:` and SVO families with "Atmosphere" in their SVO components
  (checked 2026-12-11: DECam, SDSS, SkyMapper, HSC, VISTA, 2MASS); Bessell, Gaia, HST, WISE, Spitzer, GALEX, Swift
  don't. sncosmo: ztf "No atmospheric correction", ps1 "at airmass 1.2".
- Cards: `curves.includes_atmosphere` + `notes`. Rewrote built-in and set A/B cards: only these fields, `made` and
  `made_by` changed; all curves.csv identical.
- Depth lost (4 m telescope, sky-limited top-hats): u 3650 A 0.28/0.33/0.45 mag at airmass 1.0/1.2/1.6 (water
  2.3/4.3/10 mm), g-like 4750 A 0.09/0.11/0.15, r-like 6250 A Gaussian 0.05/0.06/0.08, z-like 8800 A 0.02/0.02/0.03.

## 2026-12-11: faster SED template building (issue #41, PR #64)

- Cause: LightCurveLynx 0.8.3 `SEDTemplate.from_components` packs the grid into 3 columns and `_three_column_to_matrix`
  unpacks it with a Python loop doing `np.where` on the unique phases and wavelengths for every cell.
- Fix: `elynx.models.templates.grid_sed_template` sets the attributes `SEDTemplate.__init__` sets and builds the same
  `RectBivariateSpline(kx=ky=1)`; falls back to `from_components` for axes that aren't strictly increasing.
- Main machine: SNIax sed_templates 344.1 s -> 3.1 s (1,001 templates, 113 M cells); KN_K17 -> 8.6 s (329, 257 M
  cells; old > 10 min). Seeded 20-object runs (SNIax, SNIb-Templates, KN_K17, 2 jobs): identical values; SNIax
  6.8 -> 1.3 min, KN_K17 16.5 -> 3.1 min. KN_K17 still peaks near 7 GB RSS.
- Profile after the template fix (SNII-Templates, 100 objects, 1 job, cProfile): 461 s total; 31% dust extinction
  (astropy model call overhead, not the curve), 31% LightCurveLynx compute_saturation (filter column to_numpy:
  pandas 3 category with Arrow `str` categories, 16 ms per call on Rubin's 1.8 M rows vs 0.003 ms as object),
  8% field_groups (to_numpy(dtype=str) every call), SED evaluation itself 5%. Fixes: SurveySetup.plain_text_columns()
  in build_survey, cached field_groups, ClippedExtinctionEffect caches A(lambda)/A(V) per wavelength grid (exact).
  After: 268 s with extinction then 52%; after the dust cache, 40-object runs (2 jobs): SNIa-SALT3 0.3 -> 0.2 min,
  SNII-Templates 1.7 -> 0.5, TDE 1.3 -> 0.2. Identical values (same.py) and Parquet schemas vs master.
- JAX: not installed; LightCurveLynx 0.8.3 has only SALT2JaxModel. Not added (user: only if clearly faster without
  environment conflicts or GPU-less breakage).
- dozynki export (2026-12-11, PR #62, issue #60): `elynx export-dozynki` writes queue + cache rows for dozynki
  commit f36c449 (cache kinds antares, alerce, fink, xmatch, archival, babamul, antares_catalogs, skybot), so
  dozynki's assemble.load() finds every entry and asks no broker. Checked with dozynki's own code and the network
  blocked (tests/dozynki_check.py; runs in tests when DOZYNKI_REPO is set; stand-ins for dotenv and alerce).
  Trial on babybunny: TRAIN_03_dev, --n 1 (40 objects, all classes): 28 s, 0.96 GB peak, 9.4 MB file.
  Points: LSST detections only (no LSST non-detection alerts), ZTF detections + upper limits, MJD on the common axis,
  flux nJy = FLUXCAL x 36.31. Cutouts: noiseless LSST host image + noise (template), + Gaussian PSF with the
  detection's flux + new noise (science), difference. ZTF alert ids get {} so dozynki doesn't ask ANTARES.
- TRAIN_03_dev (2026-12-11, babybunny, branch dataset-subset / PR #66): `elynx subset .../ELYNX_TRAIN_03
  .../ELYNX_TRAIN_03_dev --per-class 1000 --seed 0`: 28,554 objects in 40 classes (17 classes < 1000 kept whole),
  17,533 hosts (5,189 exact), 17 GB Parquet only, 34.5 min on 1 core, 3.7 GB peak. Checks: HEAD/PHOT/TRUEGRID rows
  of 25 random objects per class equal to TRAIN_03 (PTROBS excepted); drawn LSST/ZTF host images and all four real
  stamp sources identical (ZTF differs only in NaN for hosts without a ZTF image); elynx_data Catalog (80 cards),
  export and make_loader work. Then babybunny's TRAIN_03 copy (167 GB) was deleted (user decision); NVMe copy kept.

## 2026-12-12: SELDON training configs (issue #42, PR #69)

- SELDON latest = skai-institute/seldon 575c4d6 (seldon_core 1.3.0, installable: `pip install --no-deps -e`; torch /
  lightning stack from conda). Separate env on babybunny: `$W/seldon_env` (conda-forge python 3.12, pytorch-gpu 2.15
  cuda 13.4 build, lightning 2.6.6, + cuda-driver-dev/cuda-cudart-dev; torchode from GitHub by pip, as SELDON's
  environment.yaml does). elynx env unchanged. SELDON checkout: `$W/seldon`.
- Changes in SELDON since 4d4b907 that matter: the parquet loader lower-cases EVERY band name (was one-letter only),
  so the legacy map's "F062" no longer matches; `to_seldon_parquet.py` band maps now also hold lower-case names.
  Batches gain `redshift_error`, and with num_views>1 a copy of every key per view (`_g0`, `_v0`..`_v3`);
  `elynx_data.seldon.SeldonDataModule` doesn't make those yet (question in PR #69). SELDON drops rows with NaN
  (`df.dropna()`), so objects need REDSHIFT_FINAL(_ERR).
- `scripts/make_seldon_config.py`: base ModularSELDON.yaml; class_mapping (our 40 models -> 14 SELDON classes, new
  GRB, FBOT); band files from survey cards (Angstrom; file names must not contain 'jwst'/'total', SELDON rescales
  those); presets jepa (4 views, bs 32) and autoencoder (1 view, bs 16; recon 1, elbo .005, energy .005, z 1).
- Runs on TRAIN_03_dev, 7 real surveys (`train03dev_real.parquet`, 432 MB, 2.5 min to write, 1 GB RAM): 28,524 of
  28,554 kept. GPU incl. 0.3 GB desktop: jepa bs32 4.06 GB (3.7 own), bs16 2.5; AE bs16 3.5 (3.2 own), bs32 5.7.
  RAM 5.1-5.5 GB. jepa 2000 steps 14 min (2.6 it/s): LeJEPA 0.64 -> 0.20, val 0.29 -> 0.23. AE 2000 steps 8 min
  (4.6 it/s): total 3990 -> 2137, recon 3512 -> 2107, redshift 472 -> 27, ELBO 5.2 -> 4.1, val total 2501.
- User 2026-12-12: SeldonDataModule updated to 575c4d6 in this PR (redshift_error = HOSTGAL_PHOTOZ_ERR, or
  SPECZ_ERR where the spec-z is used; num_views: _g0 = all points from t0 = main view's first visible point, window
  starts there; _v{i} = one of cut-at-time / band subset / random fraction / erase a stretch, t0 point forced).
  Tests compare keys/shapes/dtypes with SELDON's own loader for 1 and 4 views (18 pass in seldon_env).
  AE preset: preprocess_reconstruction_loss True. Rerun (2000 steps, bs16, 3.3 GB GPU own, 8 min): total 769 -> 181,
  recon 630 -> 161 (was 3512 -> 2107 without), redshift 135 -> 16, val total 334.
- torch.compile (train.py calls model.compile()) failed on babybunny: first missing cuda.h (fixed with
  cuda-driver-dev), then an Inductor TypeError (None path). Runs used TORCH_COMPILE_DISABLE=1.

## 2026-12-12: data folder moved to the NVMe drive (user request)

- Main machine: `data/` (19,576,263,458 bytes) copied with rsync to `/media/rodot/NVMe/elynx_data`; `rsync -a -c -n -i`
  found no differences. Conda env vars: ELYNX_DATA_DIR and the five cache variables now point there (backup of the old
  `env/conda-meta/state` in the session scratchpad); `cache/dustmaps/dustmapsrc` rewritten for the new folder.
- Check: seeded run (SNIa-SALT3 + TDE, 20 each, seed 7, jobs 2, Parquet) with the old folder and with the new one
  (old `data/` renamed during the new run, so nothing could read it): 6 files, 0 with different values.
- Old `data/` still on the home disk until the user agrees to delete it. babybunny keeps its own data folder.
- Code: `elynx paths` lists the cache variables and warns when one points outside ELYNX_DATA_DIR/cache; the two
  fetch scripts with a hard-coded project `data/` default now use ELYNX_DATA_DIR.

## 2026-12-12: ATLAS and SkyMapper (issue #36 step 1, PR #71)

- User decisions in PR #71 (also in .claude/MORE_SURVEYS_PLAN.md): made-up schedules from published numbers OK; no
  approximate filter curves; new surveys go into the TRAIN_04 run file and TRAIN_03_dev (TRAIN_03 is legacy);
  ULTRASAT/UVEX follow-up by default with an option to run independently.
- ATLAS: made-up schedule (src/elynx/surveys/atlas.py). Numbers from Tonry+2018 / Smith+2020 (read through a
  web-fetch; the Section VIII numbers of Tonry+2018 came from a summary, so only cadence/depth claims that also appear
  in the Smith+2020 abstract are used: 2-night cadence, dec > -50, 4 exposures per night, c < 19.5 dark, o < 19 with
  moon). Zero points from the SVO total-throughput curves x 0.14 m^2. Default schedule (seed 2015): 2.27 M exposures,
  752 per unit-night (published ~900), revisit 2 nights, median depth c 19.5 / o 19.0; builds in 9 s, cached.
- SkyMapper: real DR4 exposures (dr4.images, image_type ms + fs) via scripts/fetch_skymapper_visits.py, 28 requests
  of 100 nights, 10 s apart, saved to $ELYNX_DATA_DIR/skymapper. Depth per exposure from zpapprox (1 ADU in the
  exposure; checked: the implied sky brightness is plausible, r 20.7, z 18.5 mag/arcsec^2), background (ADU/pix),
  fwhm_mean, gain 0.75 ADU/e- (Onken+2024 sec 2.1), read noise 10 e- (LightCurveLynx).
- SVO SkyMapper curves are normalized to peak 1 (Bessell+2011); cards now note that (CURVE_NORMALIZED).

## 2026-12-19: LightCurveLynx 0.8.5 (issue #102, PR #129)

- Seeded run (SNIa-SALT3, TDE, SLSN-I-Magnetar, SNIax, KN_B19; n 30; rubin, ztf, jwst; seed 7) on babybunny: master
  + 0.8.4 vs this branch + 0.8.5: 15 Parquet files identical column by column (file bytes differ: metadata only).
- Template building on babybunny, one process: SNIax (1,001 templates, 113 M cells) ours 3.9 s vs upstream
  `from_components` 42 s; KN_K17 (329, 257 M) 9.9 s vs 136 s; peak RSS about equal; 40 random templates each give
  identical SEDs. Profile (200 SNIax templates, 7.5 s): `np.unique` x3 in `_three_column_to_matrix` 5.1 s (69%),
  the whole unpacking 6.6 s (88%), the spline fit 0.7 s.
- Decision (user, PR #129): keep `grid_sed_template`; draft an upstream feature request (issue #130) for the user to post.


## 2026-12-19: alerts and DIA tables (issue #35, PR #132)
- `elynx alerts DATASET --out DIR` (elynx_data.alerts): ELAsTiCC v0_9_1 Avro alerts (one per LSST detection, one
  file per night = floor(MJD - 0.5), 365-day history) and DiaObject/DiaSource/DiaForcedSource/Truth Parquet tables.
  Details, decisions and measurements: `.claude/ALERTS_PLAN.md`. fastavro 1.14.0 installed on both machines.

## 2026-12-20: host colour gradients and per-visit images (issue #30, PR #133)
- Decisions (Rodot-): bulge = oldest EAZY template, disk = host minus bulge; no gradient without a usable fit;
  per-visit noise = sky + photon noise; on the fly and a FITS command; TRAIN_03_dev on babybunny.
- Only ~28% of GalSim's COSMOS galaxies use a bulge+disk fit (use_bulgefit); 10% of those have bulge hlr > disk hlr
  (dropped). In the infrared an old bulge template can outshine a blue host: share capped at 1.
- A 7 GB GPU spike happened once on babybunny when timing 2,048 objects with gradients in one call (over the 4 GB
  rule): cap with torch.cuda.set_per_process_memory_fraction and keep batches at 256.
- Details and numbers: `.claude/HOST_IMAGES_30_PLAN.md`; docs "Host-galaxy images".


## 4MOST spectra (#37, PR #134 spec-z, PR #136 spectra; 2026-12-20)
- `hosts.specz.model: tides` and the `spectra:` section follow Frohmaier et al. 2025 (TiDES). Queue rule:
  `queue_extend: add` (each bright LSST observation adds 4 days; chosen by Rodot-).
- Tools that rebuild models from HEAD (add-spectra, add-survey) must not read whole PHOT files on babybunny:
  SLSN-I's PHOT in TRAIN_03_dev is 532 MB compressed (80 randomized surveys). add-spectra reads only LSST griz rows.
- Details and numbers: `.claude/SPECTRA_37_PLAN.md`; docs "Spectra (4MOST)".

## TRAIN_03 deleted (2026-12-22, issue #168)
- The user deleted `ELYNX_TRAIN_03` (167 GB) from the NVMe drive. Before that: all 9,972 input data files in its recipe
  were checked present in the data folder (3 rebuilt since: `hosts/cosmos2020_restframe.parquet`, `hosts/README.md`,
  `derived/zmax_table.json`), the host-image tiles are on disk, and nothing linked into it.
- `ELYNX_TRAIN_03_record/` (next to the datasets, 3.7 MB) keeps its `A_*` files, recipe files and HOSTIMG summaries.
- TRAIN_01-03 are development datasets; the paper uses only TRAIN_04 and datasets made from it, with TRAIN_03_dev as a
  placeholder. Numbers in these notes marked TRAIN_03 were measured on it before it was deleted.

## 2026-12-22: spec-z like ELAsTiCC's (issue #135, branch specz-elasticc)
- `hosts.specz.model: elasticc` reads `$ELYNX_DATA_DIR/plasticc_searcheff/{LSST+4MOST_zHOST_WFD,_DDF,LSST_SPECEFF_DES+0.2mag}.TEXT.gz`.
- Per-class factors are ELAsTiCC's SEARCHEFF_SPEC_SCALE, read from its public `survey_config/SIMGEN_MASTER_LSST_WFD.INPUT`
  (copy in `$ELYNX_DATA_DIR/elasticc_survey_config/`, fetched 2026-12-22); by CLASSID. ILOT/CART/PISN = 0 (SPEC_FILE ZERO).
- DDF centres: medians of `target_name ddf_*` visits in baseline v5.3.7. In DDFs LSST visits 1.5-29/day vs <0.41/day
  for 95% of WFD objects -> `ddf_visits_per_day: 1.0`.
- TRAIN_03_dev (read-only comparison): any spec-z 31.3% simple / 10.3% tides / 4.6% elasticc; KN classified 42%.
- add-specz reproduces a new run exactly (per-object SeedSequence([seed, crc32(class), crc32("specz:elasticc"), SNID])).

## 2026-12-22: HST stamps on the sky's frame (issue #167, branch hst-orientation)
- GalSim COSMOS 'real' galaxies (and the parametric bulge/disk betas) are in the HST frame. Fix: mirror x, then turn
  260.2 deg CCW (`hst_to_sky`). Measured with scratch scripts on TRAIN_03_dev exact matches vs Legacy Surveys r:
  PA test gives mirror + 80.2 mod 180 (IQR 79.8-80.6, n=39); full-image correlation picks 260 over 80 (329 hosts).
- After the fix: median PA difference 0.4 deg (HST), 0.7 (sersic); before 40.5.
- My #166-era scan only tried turns of -60..+60 deg, which is why it was missed.
- Every object is still turned by ANGLE_DEG (best light), so drawn images were never "wrong place"; orientation only
  matters next to real images. add-host-images --overwrite used to delete real_* stamps; now kept if hosts are same.

## 2026-12-22: per-visit atmosphere (issue #57, branch atmosphere-per-visit)
- User's answers (chat, 2026-12-22): airmass from a site latitude + object dec + random hour angle; calibrate on stars;
  G-type star (CALSPEC sun_mod_001 in $ELYNX_DATA_DIR/stars); real surveys' airmass later as a separate option (issue).
- Method: 6 basis curves at (X, PWV) in {1, 1.8, 3} x {2.3, 10}; per-band least-squares weights on a 21 x 6 grid,
  interpolated. Measured: worst 0.04% band-flux error over 224 ground bands of sets A+B (proto scripts in scratch).
- 4-m example at X=2.8: b1 (4300 A) 3000 K -21 mmag, 30000 K +43 mmag; star within 0.3 mmag.
## 2026-12-22: LightCurveLynx PR #1123 (user's issue #1122), merged 2026-12-21, not in 0.8.5
- New SEDTemplate(grid, times=, wavelengths=) constructor; from_components deprecated and no longer sorts; new checks
  (finite, >= 2 points, strictly increasing); evaluate_sed reads self.baseline_interp.
- elynx: grid_sed_template uses the new constructor when present (signature check), else the 0.8.5 fast path with
  baseline_interp = None; sorts unsorted/repeated axes itself. All 37 template libraries pass the new checks.
- Once a release with #1123 is the minimum, drop the __new__ fast path.

## 2026-12-22: T11 on ELAsTiCC (#164)
- `survey_model_transfer.elasticc` (default true): ELAsTiCC's shared-model objects are one more T11 test set
  (`held_out = ELASTICC`); features from `survey_transfer.elasticc_survey_features` (LSST pivots from elynx's
  card; cached as `survey_features_elasticc.parquet`). No ELAsTiCC object is trained on; ref/t10 use all real
  surveys. T8 itself has no ELAsTiCC test (the issue's "optionally T8" was left out).
- Run 2026-12-22 21:13 (code e910a1c, 18 min): ELASTICC cells SALT/V19 SNII/V19 SNIbc/Templates SNIbc; mean
  drop_t10 0.066, drop_t8 0.076, drop_t11 0.126, interaction -0.016. ref recall only 0.29-0.47. SNIa: t8 recall
  0.73 vs ref 0.29 but false_in_t8 0.34. Old (real-survey) cells identical to the Dec 21 run.

## 2026-12-22: false (bogus) detections (#90)
- User's answers: host term as a second number (`host_factor`, off unless set); add the false flux to FLUXCAL;
  defaults LSST 450 (design value), ZTF 160, others 0; real/bogus score -> separate issue #176.
- `elynx.bogus`: run-file `bogus` section (compat key), survey files hold the default density
  (`bogus.density_per_deg2` in rubin.yaml, ztf.yaml). Own random stream `detection_rng(seed, i, survey, "bogus")`.
- SIM_BOGUS 1 = detected only because of it (not counted for trigger/window/2048 flag); 2 = on a real detection
  (counted). A first version used a single flag and moved one trigger in the end-to-end test.

## 2026-12-23: T13, 4MOST spectra benchmark (#138)
- User on #138 (Dec 23): all suggestions OK (new test + command; train with both spectra sets, score on TiDES-like;
  TRAIN_03_dev now, ELYNX_FULL_01 later; work until ready to merge).
- `benchmarks/spectra.py`, `elynx bench spectra`, run-file `spectra:` section (5 seeds: each run takes seconds).
- More spectra: copy of TRAIN_03_dev in `benchmarks/train03dev_t13/specall/` (small files copied, PHOT/TRUEGRID/
  HOSTIMG linked; 183 MB) + `add-spectra --visits all --seed 1`: 4,572 spectra (3,392 classifiable) vs 2,336
  TiDES-like; 107 s.
- Export: 4,572 objects (3,197 / 459 / 916); 461 test objects have a TiDES-like spectrum.

## 2026-12-23: Named splits (#187)
- User answers on #187: names ELYNX_FULL_01_{TRAIN,VAL,TEST}[_SUFFIX]; template groups; only `base` at first.
- `elynx_data/named_splits.py`: SPLITS/base.{yaml,parquet} (stored draw = truth), children = rules (models, surveys
  per part, columns, window) that only narrow. `load_split(full_name)` finds the dataset as the longest prefix before
  _TRAIN/_VAL/_TEST that has SPLITS/. CLI `elynx split make|child|check|list`; run-file `splits` -> `pipeline.make_splits`
  at the end of `generate` (kept if base exists).
- Tried on TRAIN_03_dev through a folder of links in the work area (dataset untouched): 22,845 / 2,855 / 2,854, every
  model 80/10/10, 0.8 s.
- Not yet: benchmark run file naming a stored split (#187 step 4).

## 2026-12-22: TRAIN_04 renamed ELYNX_01 (#28)
- User: final paper dataset is ELYNX_01; the name stays while it is rebuilt during development (no ELYNX_02 per
  iteration). Splits ELYNX_TRAIN_01 / ELYNX_VAL_01 / ELYNX_TEST_01 (asked on #28 whether ELYNX_01_TRAIN is preferred).
  Old plan files and CHANGELOG entries keep "TRAIN_04".

## 2026-12-23: real/bogus scores (#176)
- `elynx.rb_score`: run-file `rb_score` section (compat key); survey files rubin.yaml/ztf.yaml hold
  `rb_score: {real: [mu, sigma], bogus: [mu, sigma]}` (logit-normal). ZTF fitted exactly to Duev 2019 (0.5: FNR
  1.1%, FPR 2.9%; 0.65: 1.7% each); LSST rough from DMTN-337 v0.3 (93.1% at 0.596, sigma 2 assumed). DMTN-337
  PDF read with pdftotext (Table 5: v0.1 transients 73.7% completeness at 0.5).
- Real mu lowered by snr_drop*exp(-(snr-limit)/snr_scale) and host_drop*log1p(hpsf/flux); made-up shapes.
- SIM_BOGUS == 1 scored as false; == 2 as real. Cut applied in simulate before the trigger (DETECT off).
- 200 SNe Ia: LSST 11% of detections < 0.5 (18% at S/N < 7, 6% at S/N > 20).
- Fixed: settings() of bogus and rb_score read `{}` as off (falsy); now only null/false are off.

## 2026-12-22: T12 host pictures (#138)
- `benchmarks/host_pictures.py`: own export (`exports_t12/elynx`, objects photoz + host_mags + host_position,
  Split method host grouped by picture via HostImages groups); variants lc / lc+cat / lc+cat+img (CNN 3 conv layers
  -> 32 numbers joined to the object inputs of T4's build_network). Images scaled by own edge noise (MAD).
- T12b: DECam g,r,z simulated for training; test_real = legacysurveys stamps (bad pixels zeroed; objects need 90%
  good pixels in every band and a host); test_sim scores the same objects.
- Run 2026-12-22 21:15-21:39 (code 0057614, 3 seeds): BA broad lc 0.615 / lc+cat 0.722 / lc+cat+img 0.688; fine
  0.421 / 0.451 / 0.504. T12b sim vs real: broad 0.717 / 0.708, fine 0.475 / 0.460. n_test broad 5.4k, fine 2.8k.

## 2026-12-23: per-visit atmosphere for LSST and ZTF (#172)
- Run-file `atmosphere_per_visit_real` (bool, compat key, off). Survey files rubin.yaml/ztf.yaml have a
  `visit_atmosphere` section; `build_survey` calls `visit_atmosphere.build_real` after the builder (None unless
  per_visit). Airmass from the obstable column at the visit's row (`simulate`, `airmass_obs`), capped at 3.
- LSST: curve / T(1.2, 4.3) (floor 1e-3) = raw; ZTF: raw = curve, standard = raw (no atmosphere), so ZTF has a
  colour error even at airmass 1 (g: ~12 mmag for 30,000 / 3,000 K). Shared fitting in `_fit` (made-up path
  unchanged). trim_quantile 1e-3 for LSST matches its curves (None gave up to 0.05 mag off in u for cool objects).
- Sun residual up to 1.9 mmag (LSST u, airmass 2.9): LCL 10 A grid vs the 5 A calibration grid.

## 2026-12-23: per-visit atmosphere for PS1, DECam and ATLAS (#172, follow-up)
- User on merged PR #182: "They should get a per-atmosphere visit now".
- `build_real` accepts `airmass_column: null` + `latitude` (+ `airmass_limit`): the #57 hour-angle draw (simulate
  passes airmass_obs only when airmass_column is set). PS1 Haleakala 20.71, DECam Cerro Tololo -30.17.
- ATLAS: `surveys.atlas.schedule_airmass` (GMST + site longitude - RA; SITES HKO/MLO) adds an `airmass` column at
  build time (also for cached schedules and nightly stacks). Median 1.19, 1% > 3 (counts as 3).
- Standards: PS1 airmass 1.2 (Tonry 2012); DECam SVO = DES DR1 standard bandpasses at airmass 1.2 (NOIRLab DECam
  filter page); ATLAS unknown, 1.2 assumed. trim_quantile: PS1 null (sncosmo), DECam/ATLAS 0.001 (svo_passbands).
- Colour error at airmass 2.9 (30,000 K / 3,000 K, mmag): PS1 g +21/-20, DECam g +25/-22, ATLAS c +23/-23.
- User on #184: SkyMapper and BlackGEM too (answer 1: "Yes"). SkyMapper: DR4 `airmass` column (median 1.15);
  BlackGEM: `visit_atmosphere.airmass_at` from La Silla (-29.2567, -70.7346), median 1.11. Standards: BlackGEM 1.0
  (top of atmosphere at zenith), SkyMapper 1.2 assumed. At airmass 2.9: SkyMapper u +48/-44, BlackGEM u +31/-22 mmag.
- User on #184: SkyMapper and BlackGEM too (answer 1: "Yes"). SkyMapper: DR4 `airmass` column (median 1.15);
  BlackGEM: `visit_atmosphere.airmass_at` from La Silla (-29.2567, -70.7346), median 1.11. Standards: BlackGEM 1.0
  (top of atmosphere at zenith), SkyMapper 1.2 assumed. At airmass 2.9: SkyMapper u +48/-44, BlackGEM u +31/-22 mmag.

## 2026-12-23: ELYNX_01 renamed ELYNX_FULL_01 (#28)
- User on #28: full dataset `ELYNX_FULL_01`; splits `ELYNX_<TRAIN/TEST/VAL>_01` (+ `_<suffix>`); split = a file that
  acts as a query (rows and columns) on the full dataset, not a copy per folder; 10/10/80 OK; separate issue for the
  split feature, before the ELYNX_FULL_01 run.
- Clash found: `ELYNX_TRAIN_01` is the frozen dev dataset on disk (final_10k.yaml genversion). Asked on #28.
- User on #185 (Q1): option (a): splits `ELYNX_FULL_01_TRAIN` / `_VAL` / `_TEST` (+ `_<suffix>`); dev datasets keep
  their names. On #187: questions 2 (template groups) and 3 (only `base` at first) as suggested. Paper pushed (#186).
