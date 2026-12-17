# Generalization benchmarks: plan (issues #79-#88)

Overall design: issue #79. This file tracks the build, step by step.

## T0: shared tools (#80), built (PR #97)
1. **ELAsTiCC reader:** read each class's `HEAD`/`PHOT` FITS straight from `FULL_ELASTICC_TRAIN.tar` (no unpacked
   FITS kept). Write the same Parquet layout as elynx (`<class>/parquet/<stem>_HEAD.parquet`, `_PHOT.parquet`), so
   `elynx_data.Catalog` reads both. Output: `$ELYNX_DATA_DIR/elasticc_train_parquet`.
2. **Class map:** `class_map.yaml`, elynx class -> ELAsTiCC class, plus shared groups (SN Ia, SN Ibc, SN II, SLSN,
   TDE, KN, ...). ELAsTiCC classes with no elynx match are marked `open_set`.
3. **Config:** `benchmarks/config.yaml` as in #79 (training set, test sets, subsample, class map, output folder).
4. **Features:** per object, LSST bands only, times relative to the first detection, FLUXCAL. Per band: peak flux
   and time, rise and decline times (to half peak), width, number of detections, duration. Across bands: colours at
   peak. Cached as Parquet.
5. **Report writer:** Markdown, figures, and a JSON file of all numbers. Each run records the config, dataset
   hashes (`A_DATASET.json`), git commit and seeds.

Tests: one object read from elynx FITS and Parquet gives identical features; ELAsTiCC rows round-trip.

Built as `elynx_data.benchmarks` (`elasticc`, `classes` + `class_map.yaml`, `config` + `config.yaml`,
`features`, `run_features`, `report`) with the commands `elynx bench convert-elasticc|features|show-config`.
Decisions (Rodot-, PR #97): installed subpackage; convert all of ELAsTiCC; our own features first.
Converted data: `$ELYNX_DATA_DIR/elasticc_train_parquet`.

## T1: distribution comparison report (#40), built (PR #98)
- Extra per-object quantities: cadence (`samenight`, `gap_night`; the median gap between points
  was dropped: it jumps between minutes and a day when the same-night share crosses 50%), peak magnitude per band (from the
  peak flux), and HEAD host columns (host r and i magnitudes, offset, DLR distance, host mass).
- Per shared class (main) and per group (secondary): for each quantity, counts, medians, 16/84% ranges, the
  Kolmogorov-Smirnov statistic and the Wasserstein distance divided by the pooled 16-84% range (scale-free,
  so quantities can be ranked).
- Report: a summary table ranking the biggest differences, then one section per class with histograms.
- Command: `elynx bench compare` -> `<out>/<name>/T1/`.

## T3: classification from features (#82), built (PR #99)
- Labels: the 21 shared classes (fine) and the 11 groups with ELAsTiCC members (broad).
- Models: random forest (500 trees, balanced class weights) and LightGBM (500 rounds, depth 6); 3 seeds.
- Runs: train elynx -> test ELAsTiCC (the transfer); train and test elynx (a); train and test ELAsTiCC
  (b, upper bound); class-frequency guess (c). Each with all points and with first detection + 30 days.
- Metrics: per-class precision/recall, macro F1, balanced accuracy, confusion matrices; also with classes
  weighted by rate.
First run (TRAIN_03_dev): gap closed 0.3-0.6 (balanced accuracy); worst classes are those with only 100
elynx objects. Full run 18 min on 16 cores.

## T2: telling the simulations apart (#81), built
First run (TRAIN_03_dev, 23 min on 16 cores): AUC 0.99-1.00 for every class; top features in all classes are the host
photo-z error (ELAsTiCC's is narrow and 31% missing) and the same-night share (different Rubin schedules). Shape-only
AUC 0.87-0.96 (y-band rise/decline lead: partly cadence). Added a shape-only AUC beyond the approved small form.

## T5: redshift and peak regression (#84), built (PR #104)
Targets (truth on both sides): redshift (SIM_REDSHIFT_CMB); time of peak after first detection
(SIM_PEAKMJD - first detection; PHOT MJD is on the common axis in elynx); apparent r magnitude at
SIM_PEAKMJD (ELAsTiCC SIM_PEAKMAG_r; elynx from TRUEGRID LSST r at SIM_PEAKMJD, only when inside the
grid); SN Ia SALT2 x1 and c (SNIa-SALT2 only: SIM_SALT2x1/c vs SIM_x1/c). Trees (RF, LightGBM) on the
T3 features, with and without host features; baselines: training mean, trained on ELAsTiCC. Metrics:
bias (median of predicted - true), NMAD, outlier fraction (|dz|/(1+z) > 0.15 for z), in bins of
redshift and S/N, inside the redshift range both sides cover per class. Neural regressors with T4.
First run (TRAIN_03_dev, 11 min): peak magnitude transfers well (NMAD 0.33 vs 0.27); redshift from light curves
hard for both (>40% outliers); host features help ELAsTiCC-trained much more (host libraries differ); tpeak, x1, c
barely better than the mean with simple features.
Networks (#107, PR #113): `bench regress-nn`, T4's exports and networks, Gaussian NLL (mean + log width per
target). TRAIN_03_dev GRU lc, 70 min for both nets: z transfer 0.20 (47% out) / upper 0.13 (29%); peakmag 0.33 / 0.23;
tpeak 9.5 / 6.5 d; x1, c at the mean. Widths honest in-domain (cover68 .67-.76); z after transfer too narrow (.51).

## T8: survey transfer within elynx (#87), built (PR #105)
Wavelength-based features per (object, survey): per-band peak, rise, decline, S/N placed at each band's pivot
wavelength (survey cards; randomized cards in A_CARDS) and interpolated onto a fixed observer-frame grid in
log wavelength (NaN outside the survey's bands), plus ndet, duration, samenight, gap_night. Training sets per
held-out survey X: (a) LSST, (b) real surveys except X, (c) randomized A + B, (d) b + c; test on X; split by
object; objects weighted equally. Trees (LightGBM) now; the neural version with T4.
First run (TRAIN_03_dev, ~1 h, deterministic LightGBM): Roman broad c 0.37 vs b 0.16 (self 0.83); JWST c 0.20, b 0.17, d 0.22 (self
0.74). Shallow surveys have 21-236 test objects; seed spread up to 0.13: wait for TRAIN_04.
Networks (#107, PR #113): `bench surveys-nn`, export exports_t8 (all surveys + detected, on GPU), one random
detecting survey per object view, GRU, held out Roman + JWST (null: all). TRAIN_03_dev, 2.1 h: broad Roman
a .18 b .38 c .58 (+-.18) d .67 self .92; JWST .13 .15 .18 .20 self .93. z NMAD ~0.13-0.15 (self 0.05), c fewest
outliers (Roman 28%, JWST 33%); widths honest with randomized in training (cover68 .66-.73), too small without.

## T4: classification from light curves (#83), done (PR #106)
Exports of the T3 subsample (elynx and ELAsTiCC, LSST only, same objects as T3) with elynx_data's prepare, so
one loader feeds both. Inputs per point: time since first detection, band pivot wavelength and width (from the
cards, so the same networks read any survey for T8), asinh-scaled flux / error, S/N; optional host photo-z.
GRU (2 x 64) and small transformer (4 layers, 4 heads, width 64, sine time encoding). Early stopping on an elynx
validation split. Same runs, labels and metrics as T3. Main machine GPU (<= 8 GB) in free periods, else babybunny.
First run (TRAIN_03_dev, 3.3 h, up to 100 epochs): fine lc transfer 0.25 / upper 0.50 (gap 0.45, T3 LightGBM 0.54); broad lc GRU gap 0.52 (T3 0.44).

## T6: interpolation (#85), built (PR #111)
Own exports (exports_t6: + detected flag, elynx + true_flux). Tasks: hide 20% of detected + 20% of non-detected points (>= 5 det) or
one band with >= 2 det (>= 2 such bands); score hidden points twice (scored = detected / all) vs noisy values (z, cover68, nll in units
of the point error, abs_err), truth_* on elynx. Models: linear, gp (numpy Matern 3/2 in t and lambda, l_lambda
6000 A fixed, amp + l_t per object; no george/celerite needed), gp_shared (median l_t of train fits), np
(attentive CNP, ~200k params). band_table standardizes by default: use standardize=False for real wavelengths.
Main tables: shared class groups only (group != "other"); ELAsTiCC-only classes (variables, AGN, uLens) apart.
First run (TRAIN_03_dev, 12 min): points NLL gp 2.17, np transfer 2.44+-0.07 / upper 2.28+-0.15; band np 2.46 / 2.33,
gp 2.62; shared l_t 35.2 d (elynx) vs 33.3 d (ELAsTiCC); np on ELAsTiCC-only classes NLL ~1e4 (elynx lacks them).

## T7: forecasting and early classification (#86), built (PR #112)
Reuses exports_t6 (times from first detection). Cuts 3/5/10/20/30 d; visible = t <= cut (non-detections too);
forecast targets = all points in (cut, cut + 30], scored twice (detected / all). Forecast models: last, trend (WLS on last 3 points of the
band or nearest band), gp / gp_shared (T6), gru (2 x 64; heads: class + mean/log-sd at query [dt/30, t/100, band];
trained on random cuts U(0, 45) or whole (20%), CE + NLL). Classification: gru and gru_full (whole curves only),
fine + broad, full test split, per cut + inf. Forecast scored at <= 300 test objects per class, per cut and per
horizon bin (0-3, 3-7, 7-14, 14-30 d, all cuts pooled). Template fits (SALT3/Nugent) left out (Rodot-: leave them out).
First run (TRAIN_03_dev, 47 min): forecast NLL (shared, all cuts) gru transfer 3.08-3.78 vs upper 3.17-3.87 by horizon;
gp 9.7-23, gp_shared 12-23; early BA fine gru transfer/upper 0.17/0.24 at 3 d (gap 0.63), gru_full 0.12/0.20.
Rerun with both scorings (2026-12-16, Rodot- on PR #112 "Do both and update T6 accordingly"): T6 detected
np transfer 2.50+-0.15 / upper 2.40 (points), 2.56 / 2.46 (band); all points np 1.68 / 1.65, gp 1.71. T7 gru
detected 3.16-4.40 vs upper 3.26-4.53, all points 2.30-2.54 vs 2.29-2.63; early BA fine gru 0.16/0.24 at 3 d
(gap 0.58), whole 0.30/0.42 (gap 0.67).
