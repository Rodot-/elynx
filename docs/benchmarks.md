# Benchmarks

Do models trained on elynx data work on other data? The benchmarks answer this with small models trained
on an elynx dataset and tested on ELAsTiCC's training set (another LSST simulation) and on surveys left out
of training. The plan is issue [#79](https://github.com/Rodot-/elynx/issues/79); each test has its own
issue. This page describes the shared tools (T0, issue [#80](https://github.com/Rodot-/elynx/issues/80)).
The tests themselves are added here as they are built.

## Setting up

1. Install `elynx_data` with the benchmark extras: `pip install -e packages/elynx_data[bench]`.
2. Convert ELAsTiCC's training set once (about 1.85 million objects, about 8 GB of Parquet):

   ```bash
   elynx bench convert-elasticc /path/to/FULL_ELASTICC_TRAIN.tar $ELYNX_DATA_DIR/elasticc_train_parquet
   ```

   The files are read straight from the tarball; no unpacked FITS are kept. Each class becomes a folder
   `ELASTICC_TRAIN_<class>/parquet/` with HEAD and PHOT files like elynx's. PHOT rows get `SURVEY = LSST`
   and band `Y` becomes `y`, as in elynx. ELAsTiCC's SNIDs are unique only within a class (1,383 appear in
   two classes), so each `SNID` becomes `<class>:<SNID>` (for example `TDE:68445492`); the original is in
   `SNID_ELASTICC`. The result opens with `elynx_data.Catalog` like any elynx dataset.
   An interrupted run continues where it stopped.

## The run file

One file names everything that changes between runs, so moving from TRAIN_03_dev to ELYNX_FULL_01 is a
one-line change. `elynx bench show-config` prints the shipped one:

```{literalinclude} ../packages/elynx_data/src/elynx_data/benchmarks/config.yaml
:language: yaml
```

`$VARIABLES` are read from the environment; an unset one is an error.

`split` names a split stored in the training set ({ref}`named-splits`), for example `ELYNX_FULL_01_TEST`. T3 and
T5 then train on its train part, and T3 tests elynx on its test part, the same objects for every seed. Seeds then
change only the models and the ELAsTiCC side. The other tests still draw their own splits.

## Classes

`class_map.yaml` (shipped with `elynx_data`) lists:

- **Shared classes:** 21 elynx classes made with the same model as 22 ELAsTiCC classes. ELAsTiCC's two
  SLSN-I classes (with and without a host) are one class in elynx.
- **Groups:** 12 broad classes (SN Ia, SN Ibc, SN II, SLSN, TDE, KN, ...), each with its elynx and
  ELAsTiCC members. elynx-only classes (other SN Ia models, the redback classes, ...) are in their group on the
  elynx side only. The "Fast" group (FBOTs, LFBOTs, GRB afterglows) has no ELAsTiCC members.
- **Open set:** the 10 ELAsTiCC classes with no elynx counterpart (AGN, variable stars, microlensing,
  ...), used only by the unknown-class test.

## Features

`elynx bench features` picks up to `subsample.per_class` objects of each class on each side (chosen at
random with `subsample.seed`; the same seed always picks the same objects) and computes their features.
On the elynx side only objects detected by LSST are used, because every ELAsTiCC object is.

The features use one survey (`survey`, LSST), fluxes in FLUXCAL and times in observer days from the first
detection (PHOTFLAG bit 4096), so different MJD ranges do not matter.

| Feature | Meaning |
|---|---|
| `npts_b`, `ndet_b` | points and detections in band `b` (`u g r i z y`) |
| `peak_b` | log10 of the highest flux in band `b` |
| `tpeak_b` | time of that point |
| `rise_b`, `decline_b` | days from half the peak to the peak, and from the peak to half the peak (linear interpolation) |
| `snr_b` | highest flux divided by its error |
| `ndet`, `duration` | detections in all bands; days from the first to the last detection |
| `samenight`, `gap_night` | cadence: share of gaps between points shorter than 0.5 d; median days between nights with points |
| `tpeak` | time of the brightest point in any band |
| `g_r`, `r_i`, `i_z` | colours (magnitudes) at `tpeak`, from fluxes interpolated in each band |

Missing values (a band with no points, a peak never followed by half its flux) are NaN. The features take
about 0.3 ms per object. Each feature file also has `DATASET`, `MODEL`, `SNID`, `GROUP`, `SHARED` (the
shared elynx class, or empty), the true redshift and peak time, and the host columns `HOSTGAL_MAG_r`,
`HOSTGAL_MAG_i`, `HOSTGAL_SNSEP`, `HOSTGAL_DDLR` and `HOSTGAL_LOGMASS`. Cached files made before a
feature was added are recomputed automatically.

## T1: distribution comparison

```bash
elynx bench compare            # features first if needed; report in <out>/<name>/T1/
```

For every shared class (the main result) and every broad group, and for each quantity (true redshift;
peak magnitude in each band; rise and decline in g, r, i; duration; detections; cadence; colours at peak;
peak S/N; host magnitude, separation, DLR distance and mass), the report gives counts, the share of
objects without the value, medians and 16-84% ranges on both sides, the Kolmogorov-Smirnov statistic
`ks`, and `dist`: the Wasserstein distance divided by the pooled 16-84% range. `dist` has no units, so
differences can be ranked across quantities: 0 means the same distribution, 1 a shift by about the width
of the distribution. Rank by `dist`, not by p-values: with thousands of objects almost any difference is
"significant". For narrow or whole-number quantities (cadence, detections) a small shift gives a large
`dist`; read those together with the medians.

The report starts with the largest differences, then the median `dist` of each quantity over all
classes, then one section per shared class with a table and side-by-side histograms (each scaled to the
same area, so the different sample sizes do not matter). SNANA's "no value" codes (for example a host
magnitude of 999) are treated as missing.

**First results (TRAIN_03_dev).** Redshifts, colours and peak magnitudes are close (median `dist` 0.08-0.12).
The largest differences:

- **Hosts:** host separations are larger in elynx (for TDEs 0.86″ vs 0.19″). TRAIN_03_dev was made without
  per-class host models, so TDEs were placed like any other transient. The ELYNX_FULL_01 run file turns them on
  (`hosts.class_models: true`), with central placement for TDEs.
- **Detections and duration:** elynx objects have more detections over a longer span (SN II: 6 vs 3
  detections, 26 vs 7 days). ELAsTiCC applies a detection-efficiency curve and requires its trigger;
  elynx will have detection efficiency with issue #38.
- **Cadence:** the same median gap between nights (3 days); slightly more same-night pairs in elynx (55% of
  gaps vs 47%).

## T2: telling the simulations apart

```bash
elynx bench domain             # features first if needed; report in <out>/<name>/T2/
```

A random forest (500 trees) tries to tell which simulation an object comes from, using the T3 features, for each
shared class and for all of them together. Each side contributes the same number of objects (up to 2,000 per class,
`domain.max_per_side`), and the scores come from 5-fold cross-validation.

- **AUC** (area under the ROC curve): 0.5 means the two simulations can't be told apart from these features; 1.0
  means they always can.
- **Top features:** the five features whose shuffling lowers the AUC most (permutation importance), showing *what*
  differs.
- **Without the top feature:** the AUC again after removing the most important feature. If it stays high, the
  difference is spread over many features.
- **Shape only:** the AUC from the light-curve shape alone (peak flux, rise and decline per band, colours), without
  cadence, detection counts or host columns. It asks whether the transients themselves differ, rather than how they
  were observed.

It is a diagnostic: it explains T3's gap, and checks whether an ELYNX_FULL_01 option (detection efficiency, host noise)
makes elynx harder to tell from ELAsTiCC. A high AUC alone is not a problem, because ELAsTiCC is another simulation,
not the truth.

**First results (TRAIN_03_dev).** Every class is told apart almost perfectly (AUC 0.99-1.00), and removing the top
feature hardly changes that (0.97-1.00). The two features in every class's top five are:

- **The host photo-z error.** ELAsTiCC's is narrow (16-84%: 0.032-0.049) and missing for 31% of objects; elynx uses
  COSMOS2020's own errors (0.015-0.44).
- **The share of gaps within one night** (16-84%: 0.50-0.59 in elynx, 0.43-0.50 in ELAsTiCC). The two simulations use
  different Rubin observing schedules.

With the shape features only, the AUC is lower but still high (0.87-0.96; all classes 0.94). The y-band rise and
decline times lead; they depend on how often the sparse y band is observed, so part of this is cadence too.

## T3: classification from features

```bash
elynx bench classify           # features first if needed; report in <out>/<name>/T3/
```

Classifiers are trained on the features of one side and tested on held-out objects (20% of each class,
`classify.test_fraction`):

| Run | Trained on | Tested on | Meaning |
|---|---|---|---|
| `transfer` | elynx | ELAsTiCC | does a classifier trained on elynx work on another simulation? |
| `elynx` | elynx | elynx | how well the classes separate in elynx |
| `upper` | ELAsTiCC | ELAsTiCC | the best a model of this kind does on ELAsTiCC |
| `guess` | class frequencies | ELAsTiCC | the baseline |

- **Labels:** `fine`, the 21 shared classes, and `broad`, the 11 groups with ELAsTiCC members. For
  `broad`, elynx trains on every member of a group (for example all SN Ia models).
- **Models:** a random forest (500 trees, balanced class weights) and LightGBM (500 rounds, depth 6,
  balanced; scikit-learn's HistGradientBoosting if LightGBM is not installed), each with 3 seeds.
- **Features:** light-curve features only (`lc`), and with host photo-z, magnitudes and separation
  (`lc+host`). Point counts per band are left out: they depend on how long each simulation keeps
  observing, not on the object.
- **Windows:** all points, and only the first 30 days after the first detection (`windows`; what an alert
  broker has seen by then).
- **Scores:** balanced accuracy (the mean recall over classes), macro F1, accuracy, and a rate-weighted
  accuracy in which each test object counts as its class's rate in elynx. The rates come from the
  dataset's requested class sizes (`n_req` in `A_MODEL_SUMMARY.json`), which TRAIN_03 set in proportion
  to the rates with a floor of 100, so the rarest classes count a little more than their rate.
  `gap_closed` = (transfer − guess) / (upper − guess): 1 means training on elynx is as good as training on
  ELAsTiCC itself, 0 means no better than guessing.
- **Output:** tables of every run (means and spreads over seeds), recall per class, and confusion
  matrices.

**First results (TRAIN_03_dev, all points).** Balanced accuracy on ELAsTiCC's held-out objects:

| Labels | Features | Model | transfer | upper | guess | gap closed |
|---|---|---|---|---|---|---|
| fine (21) | lc | random forest | 0.23 | 0.34 | 0.05 | 0.62 |
| fine (21) | lc | LightGBM | 0.22 | 0.37 | 0.05 | 0.54 |
| broad (11) | lc | LightGBM | 0.30 | 0.58 | 0.09 | 0.44 |
| broad (11) | lc+host | LightGBM | 0.38 | 0.75 | 0.09 | 0.44 |

The spread over seeds is about 0.003. Training on elynx closes 30-60% of the gap. The classes that transfer
worst (CART, SN Iax, ILOT, PISN, KN) have only 100 objects in TRAIN_03_dev, so about 80 training examples
against 4,000 on the ELAsTiCC side; ELYNX_FULL_01 will have more. The 30-day results are a little lower. T1's
differences (more detections in elynx, host separations) are likely causes; T2 will rank them.

## T4: classification from light curves

```bash
elynx bench sequence           # exports and features first if needed; report in <out>/<name>/T4/
```

As T3, but small neural networks read the light-curve points themselves instead of a fixed list of
features. Networks can pick up details that features hide (exact cadence patterns, noise levels), so
comparing T4 with T3 shows whether those details make transfer from elynx worse.

- **Data:** the same objects as T3, exported for each side with `elynx_data`'s own tools (into
  `<out>/<name>/exports/elynx` and `.../elasticc`), LSST points only, at most 400 points per object
  (longer light curves are thinned evenly). Each side is split by class into train (70%), validation
  (10%) and test (20%), so the test objects are not exactly T3's.
- **Inputs per point:** days since the first detection, the band's pivot wavelength and relative width
  (from the survey card, so the same network can read any survey's bands), flux and flux error (scaled
  with asinh), and S/N. The `lc+photoz` variant adds the host photo-z and its error.
- **Networks:** a GRU (2 layers of 64) and a small transformer (4 layers, 4 heads, width 64, times
  encoded with sines). Both pool over the points (mean and maximum) and end in a small classifier.
- **Training:** class-balanced cross-entropy, AdamW, at most 100 epochs, stopping after 8 epochs without a
  better balanced accuracy on the training side's validation split (never on ELAsTiCC for
  elynx-trained networks); 3 seeds. GPU memory is capped at `sequence.gpu_memory_gb` (8 GB).
- **Runs, labels and scores:** as T3 (`transfer`, `elynx`, `upper`; `fine` and `broad`). Instead of a
  `guess` run, guessing is taken as 1 / number of classes (what it scores in balanced accuracy), and
  `gap_closed` is computed from it as in T3.

**First results (TRAIN_03_dev, 3.3 hours on one GPU).** Balanced accuracy on ELAsTiCC's held-out objects
(means over 3 seeds, which differ by at most 0.02):

| Labels | Inputs | Network | transfer | upper | gap closed | T3 LightGBM gap closed |
|---|---|---|---|---|---|---|
| fine (21) | lc | GRU | 0.25 | 0.50 | 0.45 | 0.54 |
| fine (21) | lc | transformer | 0.25 | 0.50 | 0.45 | 0.54 |
| fine (21) | lc+photoz | transformer | 0.31 | 0.60 | 0.47 | |
| broad (11) | lc | GRU | 0.40 | 0.69 | 0.52 | 0.44 |
| broad (11) | lc+photoz | GRU | 0.51 | 0.80 | 0.59 | |

Trained on ELAsTiCC, the networks beat the feature-based models clearly (0.50 against 0.37 for the fine
classes). Trained on elynx, they gain little (0.25 against 0.22), so for the fine classes they close less
of the gap than T3. For the broad groups they close about as much or a little more. What networks use to
separate similar classes is partly specific to one simulation, as T2 suggests.

## T5: estimating physical numbers

```bash
elynx bench regress            # features first if needed; report in <out>/<name>/T5/
```

Regressors are trained on elynx features and tested on ELAsTiCC's held-out objects (20% of each class), as in T3.

| Target | Meaning | elynx truth | ELAsTiCC truth |
|---|---|---|---|
| `z` | redshift | `SIM_REDSHIFT_CMB` | `SIM_REDSHIFT_CMB` |
| `tpeak` | days from the first LSST detection to the true peak | `SIM_PEAKMJD` | `SIM_PEAKMJD` |
| `peakmag_r` | apparent LSST r magnitude at the true peak time | noiseless r flux at `SIM_PEAKMJD` (`TRUEGRID`) | `SIM_PEAKMAG_r` |
| `x1`, `c` | SALT2 stretch and colour (SNIa-SALT2 only) | `SIM_x1`, `SIM_c` | `SIM_SALT2x1`, `SIM_SALT2c` |

- **Runs:** `transfer` (trained on elynx), `upper` (trained on ELAsTiCC) and `mean` (always the training mean).
- **Models:** a random forest (300 trees) and LightGBM, each with 3 seeds; light-curve features only (`lc`) and with
  host features (`lc+host`). The host photo-z is left out when estimating redshift, since it is a redshift estimate
  itself.
- **Common range:** each class is used only inside the redshift range both simulations cover, so a bias at high
  redshift can't come from one side having no objects there.
- **Scores:** bias (median of predicted − true) and NMAD, the typical scatter (1.4826 × the median absolute deviation
  from the median). For redshift both use (predicted − true)/(1 + z), plus the outlier share, |Δz|/(1 + z) > 0.15.
  The same scores are given in bins of true redshift and of peak signal-to-noise.
- **Networks:** `elynx bench regress-nn` runs the same test with T4's networks (below).

**First results (TRAIN_03_dev, random forest; full run 11 min on 16 cores).** NMAD on ELAsTiCC's held-out objects:

| Target | Features | Trained on elynx | Trained on ELAsTiCC | Training mean |
|---|---|---|---|---|
| `z` (Δz/(1+z)) | lc | 0.19 (46% outliers) | 0.17 (42%) | 0.23 (55%) |
| `z` | lc+host | 0.16 (41%) | 0.11 (22%) | 0.23 (55%) |
| `peakmag_r` (mag) | lc | 0.33 | 0.27 | 1.01 |
| `tpeak` (days) | lc | 9.6 | 8.3 | 11.9 |
| `x1` | lc | 0.83 | 0.80 | 0.85 |
| `c` | lc | 0.068 | 0.065 | 0.067 |

- **Peak magnitude transfers well:** trained on elynx, the scatter is 0.33 mag, against 0.27 when trained on
  ELAsTiCC and 1.0 for the mean.
- **Redshift from the light curve alone is hard for both** (over 40% outliers), and it transfers almost as well as
  training on ELAsTiCC. The estimates are pulled towards the middle: too high at low redshift and too low at high
  redshift. Host magnitudes and separation help much more when training on ELAsTiCC itself (22% outliers) than from
  elynx (41%): the two host libraries differ (COSMOS2020 against cosmoDC2), as T1 and T2 also find.
- **Peak time, x1 and c are barely better than the mean** with these simple features, whichever side trains. They need
  the whole light curve (T4) or a model fit, not a test of elynx.

### T5 with networks

```bash
elynx bench regress-nn         # T4's exports; report in <out>/<name>/T5nn/
```

T4's networks (GRU and transformer) read the LSST points and give, for every target at once, an estimate and a
width (its 1-sigma uncertainty). They are trained by Gaussian likelihood and stopped early on the validation split.

- **Data:** T4's exports and split; targets and the common-range rule from T5.
- **Runs:** `transfer` (trained on elynx, tested on ELAsTiCC), `upper` (trained and tested on ELAsTiCC), `elynx`
  (trained and tested on elynx) and `mean`; 3 seeds (`regress_nn` in the run file).
- **Variants:** light curve only (`lc`) and with the host photo-z (`lc+photoz`, redshift not scored).
- **Scores:** T5's, plus whether the widths are honest: the share of true values within 1 and 1.96 widths (ideal
  0.68 and 0.95) and the typical error in widths (ideal 1).

**First results (TRAIN_03_dev, GRU, light curve only; 70 minutes on one GPU for both networks).** NMAD on ELAsTiCC's held-out
objects, with T5's random forest for comparison:

| Target | Trained on elynx | Trained on ELAsTiCC | Random forest, elynx / ELAsTiCC | Training mean |
|---|---|---|---|---|
| `z` (Δz/(1+z)) | 0.20 (47% outliers) | 0.13 (29%) | 0.19 / 0.17 | 0.23 |
| `peakmag_r` (mag) | 0.33 | 0.23 | 0.33 / 0.27 | 1.01 |
| `tpeak` (days) | 9.5 | 6.5 | 9.6 / 8.3 | 12.0 |
| `x1` | 0.81 | 0.80 | 0.83 / 0.80 | 0.82 |
| `c` | 0.066 | 0.063 | 0.068 / 0.065 | 0.063 |

- **Networks use the light curve better, but only when trained on ELAsTiCC:** redshift outliers fall from 42% to 29%
  and peak-time scatter from 8.3 to 6.5 days. Trained on elynx, they score about the same as the random forest, so
  the gap between the two simulations is larger for networks.
- **The widths are honest on the side the network was trained on** (68% coverage 0.67-0.75), **but too small after
  transfer for redshift:** only 51% of ELAsTiCC's true redshifts fall within one width (errors 1.3 widths). Peak
  magnitude and time transfer with nearly honest widths (0.65-0.70).
- **x1 and c stay at the mean** even with the whole light curve. The transformer is no better than the GRU here.

## T6: interpolation

```bash
elynx bench interpolate        # exports first if needed; report in <out>/<name>/T6/
```

Many classifiers first fill the gaps in each light curve (for example with a Gaussian process, as
AVOCADO does). T6 hides some measured points and asks models to predict them from the rest, then checks
whether a model trained on elynx predicts ELAsTiCC's points as well as one trained on ELAsTiCC.

- **Data:** the T3 objects, exported as for T4 (same train, validation and test split) into
  `<out>/<name>/exports_t6/`, with each point's detection flag; elynx's export also has the noiseless
  flux. At most `interpolate.test_per_class` (300) test objects per class are scored on each side.
- **Two tasks**, with the same hidden points for every model:
  - `points`: 20% of each object's detected points and 20% of its non-detections, chosen at random
    (objects with at least 5 detections).
  - `band`: every point of one band that has at least 2 detections (objects with at least two such
    bands), so the model must work out the missing colour.

  Models see everything else. Every score is given twice: at the hidden detected points only
  (`scored` = `detected`), and at every hidden point, non-detections included (`all`). The second also
  rewards a model for knowing when a source is too faint to detect.
- **Models:**
  - `linear`: straight lines between the neighbouring points of the same band. For a hidden band it
    copies the nearest band in wavelength. No training.
  - `gp`: a Gaussian process in time and wavelength (Matérn 3/2 kernel, wavelength scale fixed at
    6000 Å, as AVOCADO). Its size and time scale are fit to each object, so it needs no training: it is
    the reference.
  - `gp_shared`: the same, but with one time scale for all objects, the median of fits to the training
    side's objects. Only the size is fit per object, so this version can transfer (or fail to).
  - `np`: a neural process trained on the training side: it encodes the visible points (3 layers of 128),
    lets each hidden point attend to them, and predicts a value and an error (3 layers of 128; about
    200,000 parameters). Trained with random hiding of both kinds, on every hidden point, stopping on the
    validation split; 3 seeds.
- **Scores**, against the measured (noisy) value, since ELAsTiCC has no noiseless flux:
  - `z` = (predicted − measured) / √(predicted variance + measured error²). If the predicted errors are
    right, `z` has spread 1 (`z_std`, and `z_nmad`, which ignores outliers) and 68% of points have
    |z| < 1 (`cover68`).
  - `nll`: mean negative log-likelihood of the measured value, in units of its error, so it doesn't
    depend on the flux scale. Lower is better.
  - `abs_err`: median |predicted − measured| / measured error.
  - On elynx, `truth_*` compares with the noiseless flux instead.
- **Runs:** `elynx`, `transfer` and `upper`, as in T4. `linear` and `gp` have no training, so their
  `transfer` and `upper` are the same numbers. The main tables use only the class groups both sides
  have; ELAsTiCC's classes that elynx doesn't simulate (variable stars, AGN, microlensing) are scored
  separately. Scores per class group are in `by_group.csv`.

**First results (TRAIN_03_dev, 12 minutes: GPs on 16 cores, the neural process on one GPU).** Negative
log-likelihood per hidden point (lower is better) and the share inside the 68% interval (0.68 is right),
on ELAsTiCC's test objects of the shared class groups. Hidden detected points only:

| Task | Model | trained on elynx (`transfer`) | trained on ELAsTiCC (`upper`) | inside 68%: transfer / upper |
|---|---|---|---|---|
| points | linear | 17.8 | 17.8 | 0.55 / 0.55 |
| points | GP, per object | 2.17 | 2.17 | 0.65 / 0.65 |
| points | GP, shared time scale | 2.29 | 2.28 | 0.66 / 0.66 |
| points | neural process | 2.50 ± 0.15 | 2.40 ± 0.09 | 0.76 / 0.79 |
| band | linear | 22.7 | 22.7 | 0.33 / 0.33 |
| band | GP, per object | 2.62 | 2.62 | 0.62 / 0.62 |
| band | GP, shared time scale | 2.69 | 2.70 | 0.61 / 0.61 |
| band | neural process | 2.56 ± 0.15 | 2.46 ± 0.08 | 0.71 / 0.73 |

Every hidden point, non-detections included:

| Task | Model | trained on elynx (`transfer`) | trained on ELAsTiCC (`upper`) | inside 68%: transfer / upper |
|---|---|---|---|---|
| points | linear | 5.66 | 5.66 | 0.64 / 0.64 |
| points | GP, per object | 1.71 | 1.71 | 0.71 / 0.71 |
| points | GP, shared time scale | 1.76 | 1.76 | 0.72 / 0.72 |
| points | neural process | 1.68 ± 0.02 | 1.65 ± 0.03 | 0.70 / 0.71 |
| band | linear | 6.13 | 6.13 | 0.58 / 0.58 |
| band | GP, per object | 1.86 | 1.86 | 0.73 / 0.73 |
| band | GP, shared time scale | 1.90 | 1.90 | 0.73 / 0.73 |
| band | neural process | 1.74 ± 0.02 | 1.70 ± 0.03 | 0.69 / 0.70 |

(± is the spread over 3 seeds.) What this shows:

- **Shared classes transfer well.** The neural process trained on elynx scores within about 0.1 of one
  trained on ELAsTiCC, about the seed spread. On detected points its errors are a little too cautious
  (76% inside the 68% interval).
- **The shared GP time scale is nearly the same on both sides** (35.2 days from elynx, 33.3 from
  ELAsTiCC), so it transfers with no loss.
- **The GP fit per object is best at filling single detected points; the neural process is best at a
  missing band**, where it has learned typical colours, and best overall once non-detections count: it
  knows when a source is too faint to see.
- **Classes elynx lacks don't transfer.** On ELAsTiCC's variable stars, AGN and microlensing events, the
  elynx-trained neural process is badly overconfident (mean log-likelihood in the thousands, against 5
  for the ELAsTiCC-trained one). The GP fit per object doesn't depend on training, so it is unaffected.


## T7: forecasting and early classification

```bash
elynx bench forecast           # uses T6's exports (made first if needed); report in <out>/<name>/T7/
```

Alert brokers have to act on a transient after only a few detections: guess what it is, and how it
will change. T7 cuts each test light curve 3, 5, 10, 20 and 30 days after its first detection and keeps
every point up to the cut, non-detections included, as a broker would have seen it.

- **Data:** T6's exports (the T3 objects; same train, validation and test split; times counted from the
  first detection).
- **Forecasting:** predict the points of the 30 days after the cut. At most `forecast.test_per_class`
  (300) test objects per class are scored on each side, with T6's scores (`nll`, `cover68`, `z_std`,
  `abs_err`), per cut and per 0–3, 3–7, 7–14 and 14–30 days ahead. As in T6, every score is given twice:
  at the detected points only, and at every point, so that predicting a fade below the detection limit
  also counts.
  - `last`: the last point of the same band (or the nearest band in wavelength), with its error.
  - `trend`: a weighted straight line through the last three points of that band, extended forward, with
    the line's own uncertainty.
  - `gp` and `gp_shared`: T6's Gaussian processes, fit to the points before the cut and extended forward.
  - `gru`: a GRU like T4's (2 layers of 64) reading the points before the cut, with two heads: class
    probabilities, and a predicted value and error for any later time and band. It is trained on curves
    cut at random times (0–45 days after the first detection, or left whole), with both losses (the
    forecast loss uses every later point, non-detections included); 3 seeds.
- **Early classification:** classify every test object from its points up to each cut, and from the
  whole curve (`inf`). Balanced accuracy, macro F1 and the gap closed (as T3) per cut, at the 21 shared
  classes and the 11 groups.
  - `gru`: the two-headed GRU above.
  - `gru_full`: the same network trained on whole light curves only, as in T4, to show what training on
    cut curves adds.
- **Runs:** `elynx`, `transfer` and `upper`, as in T4. Models without training have the same `transfer`
  and `upper` numbers. Forecast tables use only the class groups both sides have, as in T6.
- **Not included:** fitting class templates (SALT3, Nugent) and evolving them forward. They cover only
  some classes and need a redshift for each object; the Gaussian process already gives a forecast with no
  training.

**First results (TRAIN_03_dev, 55 minutes: Gaussian processes on 16 cores, the GRUs on one GPU).**
Forecasts on ELAsTiCC's test objects of the shared class groups, all cuts together: negative
log-likelihood per point (lower is better), at the detected points / at every point:

| Model | 0–3 days ahead | 3–7 | 7–14 | 14–30 |
|---|---|---|---|---|
| GRU, trained on elynx (`transfer`) | 3.16 / 2.30 | 3.37 / 2.34 | 3.79 / 2.42 | 4.40 / 2.54 |
| GRU, trained on ELAsTiCC (`upper`) | 3.26 / 2.29 | 3.50 / 2.36 | 3.93 / 2.45 | 4.53 / 2.63 |
| GP, time scale from elynx | 11.9 / 4.96 | 20.8 / 7.12 | 23.4 / 7.19 | 15.0 / 4.90 |
| GP, per object | 9.69 / 4.26 | 17.4 / 6.16 | 23.0 / 7.05 | 16.6 / 5.20 |
| straight line | 39.1 / 15.3 | 50.9 / 18.3 | 68.2 / 22.2 | 82.8 / 25.4 |
| last value | 57.9 / 19.9 | 81.6 / 25.5 | 105 / 29.5 | 121 / 31.0 |

Early classification of ELAsTiCC's test objects, balanced accuracy trained on elynx / trained on ELAsTiCC
(guessing: 0.05 for 21 classes, 0.09 for 11 groups):

| Level | GRU trained on | 3 days | 10 days | 30 days | whole curve |
|---|---|---|---|---|---|
| 21 classes | cut curves | 0.16 / 0.24 | 0.20 / 0.29 | 0.25 / 0.37 | 0.30 / 0.42 |
| 21 classes | whole curves | 0.12 / 0.20 | 0.14 / 0.24 | 0.18 / 0.34 | 0.26 / 0.50 |
| 11 groups | cut curves | 0.27 / 0.41 | 0.33 / 0.47 | 0.42 / 0.58 | 0.48 / 0.64 |
| 11 groups | whole curves | 0.23 / 0.36 | 0.26 / 0.42 | 0.35 / 0.55 | 0.46 / 0.70 |

(Means over 3 seeds; the spread is at most 0.03 in balanced accuracy, and 0.42 in log-likelihood at the
detected points, 0.16 at every point.) What this shows:

- **Forecasting transfers fully.** The GRU trained on elynx forecasts ELAsTiCC as well as one trained on
  ELAsTiCC, at every horizon, both ways of scoring. At detected points its errors are a little too
  cautious close to the cut and a little too confident weeks ahead (81% to 65% inside the 68% interval).
- **Gaussian processes need the peak.** Fit to a few early points, they don't know a transient will rise
  and fall (log-likelihood 28 three days after the first detection, 9.3 at every point); by 30 days they
  reach 3.3 (2.3). The last value and a straight line are far worse.
- **Counting non-detections narrows the gaps but changes no ranking.** Predicting that a source stays
  faint is easier than predicting its flux, so every model scores better at every point.
- **Early classification transfers about as well as late.** The elynx-trained GRU closes 58% of the gap to
  an ELAsTiCC-trained one three days after the first detection (56% for the 11 groups), and 67% with
  whole curves.
- **Training on cut curves matters.** The network trained on whole curves is better on whole curves but
  much worse early (0.12 against 0.16 at three days, 21 classes). On whole curves it matches T4 (0.50 when
  trained on ELAsTiCC).

## T8: survey transfer within elynx

```bash
elynx bench surveys            # report in <out>/<name>/T8/
```

The same elynx objects are seen by many surveys. A classifier is trained on some surveys and tested on a real survey
it never saw. No ELAsTiCC data is needed.

- **Features for any filter set:** for each object and survey, the per-band features of T3 (peak flux, rise and
  decline times, S/N, time of peak) are placed at each band's pivot wavelength, from the survey cards (`A_CARDS` for
  randomized surveys). They are then interpolated onto a fixed grid of 8 observer-frame wavelengths from 3,500 to
  25,000 Å (`surveys.grid`). Grid points outside a survey's bands stay empty. Detections, duration and the two
  cadence features are added.
- **Training sets, for each held-out real survey X:** `a` LSST only; `b` the other real surveys; `c` the randomized
  surveys only; `d` b + c; `self` X itself, the best case.
- **Test:** X's observations of objects held out from training (20% of each class); objects are split once per seed,
  so no object is in both. Each training row is weighted so every object counts once, however many surveys saw it.
- **Model:** LightGBM (300 rounds), 3 seeds, for the 40 classes and the 12 broad groups, plus a LightGBM regressor for
  redshift with T5's scores.
- **Held-out surveys:** ZTF, PS1, ATLAS, SkyMapper, BlackGEM, Roman, JWST, DECam and Euclid (`surveys.held_out`).
  Shallow surveys detect only nearby objects: in TRAIN_03_dev, ZTF, PS1, ATLAS, SkyMapper, BlackGEM, DECam and Euclid
  each detect 144-1,197 of the 28,554 objects, so their test sets are small and their scores noisy. The report gives
  the counts.

**First results (TRAIN_03_dev, about an hour on 16 cores).** Balanced accuracy on the 12 broad groups (chance 0.083) for
the two held-out surveys with large test sets (scores vary by at most 0.02 between seeds):

| Held out | a: LSST | b: other real | c: randomized | d: b + c | self |
|---|---|---|---|---|---|
| Roman (5,693 test objects) | 0.13 | 0.16 | 0.37 | 0.36 | 0.83 |
| JWST (5,572) | 0.08 | 0.17 | 0.20 | 0.22 | 0.74 |

- **Randomized surveys help most where the real ones don't reach:** Roman's infrared bands are covered by the
  randomized surveys but by few real ones. For JWST, randomized training is a little better than real (0.20 against
  0.17), and the two together best.
- **The gap to training on the survey itself is still large** (0.36 against 0.83 for Roman), as in the paper's
  earlier test with a small network.
- **The shallow surveys** (ZTF, PS1, ATLAS, SkyMapper, BlackGEM, DECam, Euclid) have 21-236 test objects each in
  TRAIN_03_dev, and scores vary by up to 0.13 between seeds. Their rows in the report should wait for ELYNX_FULL_01.

### T8 with networks

```bash
elynx bench surveys-nn         # report in <out>/<name>/T8nn/
```

The same test with T4's GRU reading the points directly. One export holds T8's objects with every survey; T8's
first-seed test objects are the test split.

- **Training:** each time an object is shown, one survey of the training set that detected it is drawn at random,
  and only that survey's points are used (times from its first detection, at most 400 points). Testing uses the
  held-out survey's points only. Classes are weighted equally.
- **Redshift:** a second network per training set estimates redshift and its width (`surveys_nn.redshift`).
- **Held out:** Roman and JWST by default (`surveys_nn.held_out`), the two with large test sets; `null` runs all of
  T8's (about 3.5 times longer). The transformer is an option (`surveys_nn.models`), about 5 times slower.

**First results (TRAIN_03_dev, 2 hours on one GPU).** Broad groups, balanced accuracy (spread over 3 seeds in brackets),
with T8's trees for comparison:

| Held out | a: LSST | b: other real | c: randomized | d: b + c | self |
|---|---|---|---|---|---|
| Roman, network | 0.18 | 0.38 | 0.57 (± 0.15) | 0.67 | 0.92 |
| Roman, trees | 0.13 | 0.16 | 0.37 | 0.36 | 0.83 |
| JWST, network | 0.13 | 0.15 | 0.18 | 0.20 | 0.93 |
| JWST, trees | 0.08 | 0.17 | 0.20 | 0.22 | 0.74 |

Redshift scatter (NMAD of Δz/(1+z)) and outlier share:

| Held out | a | b | c | d | self |
|---|---|---|---|---|---|
| Roman, network | 0.15 (41%) | 0.16 (39%) | 0.13 (28%) | 0.15 (31%) | 0.05 (7%) |
| Roman, trees | 0.22 | 0.19 | 0.19 | 0.18 | 0.08 |
| JWST, network | 0.14 (45%) | 0.14 (39%) | 0.14 (33%) | 0.15 (37%) | 0.05 (5%) |
| JWST, trees | 0.18 | 0.16 | 0.27 | 0.28 | 0.07 |

- **For Roman the networks transfer much better than the trees,** and randomized surveys help most: 0.67 with real
  and randomized together, against 0.38 with real surveys only. One seed of `c` scored much lower than the others,
  so that cell is uncertain.
- **For JWST nothing transfers well** (0.20 at best against 0.93 on JWST itself). Its infrared bands are far from the
  other surveys', and the randomized ones don't fill the gap at JWST's depth.
- **Redshift:** training on randomized surveys gives the fewest outliers for both, and the networks beat the trees in
  every cell. The widths are honest (68% coverage 0.66-0.73) when the randomized surveys are in training, and too small
  (0.52-0.61) without them.

## T9: unknown classes

```bash
elynx bench classify           # T3 first: it saves the models T9 uses
elynx bench sequence           # T4 (optional): saves the networks, for the network scores
elynx bench openset            # report in <out>/<name>/T9/
```

ELAsTiCC has 10 classes elynx doesn't simulate: AGN, Cepheids, δ Scuti stars, dwarf novae, eclipsing binaries,
M-dwarf flares, RR Lyrae and three microlensing classes (`open_set` in the class map). A model trained on
elynx's transients should flag them as "not one of mine" rather than put them into a transient class (issue
[#88](https://github.com/Rodot-/elynx/issues/88)).

- **Objects:** every ELAsTiCC object of the subsample in a shared class ("known") or an open-set class
  ("unknown"). All of them are unseen, since the models were trained on elynx only.
- **Models:** T3 and T4 keep the models they train on elynx for their first seed (`T3/models/*.joblib`,
  `T4/models/*.pt`; `save_models: false` turns this off), so T9 tests exactly the models whose scores T3 and T4
  report. A missing T3 model is an error; missing T4 networks are left out of the report.
- **Scores** (higher = more likely unknown):
  - **T3 classifiers:** one minus the highest class probability, and the entropy of the probabilities;
  - **T4 networks:** the same two, and the distance in the network's internal representation to the nearest elynx
    class centre (standardized with elynx's training objects);
  - **isolation forest:** 300 trees on elynx's light-curve features (`openset.trees`); missing values take
    elynx's median.
- **Metrics per score:** the AUC (the chance that a random unknown object scores higher than a random known one;
  0.5 is chance) and `caught`, the share of unknowns flagged when the threshold lets 95% of known objects pass
  (`openset.keep_known`). Per unknown class, for the T3 classifier with the highest AUC on full light curves
  (any class level and features): its AUC against all known objects, and the known class it is most often put in.
- **Windows:** full light curves, and only the first days after the first detection (the run file's `windows`,
  30 days by default), where the test is harder and closer to how alert brokers work. T3 uses its window models;
  the networks see only the points up to the cut.

Periodic and stochastic variables look very different from transients over a whole season, so the full-light-curve
test is easy for some classes; the 30-day window is the more useful number. If elynx gets non-transient classes
(#33), they become shared classes and this test should be rerun with what remains unseen.

## Reports

Each test writes a folder with `report.md`, `figures/` and `results.json`. `results.json` holds every
number and the provenance: the run file, the git commit, and each dataset's name and the SHA-256 of its
`A_DATASET.json`, so results from different runs can be compared and traced to the exact data.

For the dashboard's views, some tests also store:

- **`confusion`** (T3, T4, T8, T9): counts of each (true class, predicted class) pair, first seed. For T9, each
  unknown class against the known class it was put in.
- **`roc`** (T3, T9): ROC curves, binned to about 50 (T3) or 100 (T9) points each. T3: each class against the rest,
  full light curves, first seed; T9: unknown against known, for every score.
- **`predictions.parquet`** (T3, T4, T8), next to `results.json`: one row per test object (dataset, model, SNID,
  true and predicted class, the predicted class's probability), first seed. T3 stores full light curves only.

## T10: model transfer

```bash
elynx bench model-transfer     # report in <out>/<name>/T10/
elynx bench model-transfer-nn  # the same with T4's GRU (family-out folds); report in <out>/<name>/T10nn/
```

T8 asks how well a classifier works on a survey it never saw; T10 asks how well it works on an astrophysical
model it never saw (issue [#139](https://github.com/Rodot-/elynx/issues/139)). Real transients match no
simulation model exactly, so this is a proxy for what to expect on real data.

- **Folds:** in each broad class with more than one model, one model (`unit: model`), or one family of models made
  the same way (`unit: family`), is left out of training. Families with only one model in the class, and families
  that are the whole class, get no family fold. Classes with one model (TDE, PISN, CART, SN Iax) stay in training
  but are never held out.
- **Families:** set in the run file (`model_transfer.families`); a model not listed is its own family. The
  defaults group models by where they come from: SALT (SALT2, SALT3, lensed, 03fg-like), Nugent's templates, s11,
  the V19 templates, the `-Templates` set, the PLAsTiCC MOSFIT grids, the POSSIS kilonova grid and the redback
  models. To make, for example, 91T-like SNe Ia their own case, move them to a family of their own.
- **Settings:** `elynx` (train and test within elynx, all broad classes); `elasticc` (within ELAsTiCC: its SN Ibc,
  SN II and kilonova classes; its SLSN-I with and without a host count as one model); `cross` (trained on elynx
  without the model, tested on all of ELAsTiCC's objects of the same model).
- **Scores:** `recall_in`, the share of the held-out model's test objects put in the right broad class by a
  classifier trained with it (same split and seed); `recall_out`, the same without it; the `drop` between them; the
  balanced accuracy on all other test objects, with and without it; and where its objects go instead.
- **Model:** T3's LightGBM on the light-curve features (`host_features: true` adds the host ones), 3 seeds, full
  light curves and the run file's `windows`.
- **With networks (`model-transfer-nn`):** T4's GRU on the light-curve points (T4's exports: LSST points; train 70%,
  val 10%, test 20% per model), broad classes ELAsTiCC has, family-out folds only (to keep GPU time down). For each
  seed and training side, one network is trained with everything and one without each family; held-out objects are
  left out of both training and validation. `cross` tests the elynx-trained networks on the test split of
  ELAsTiCC's export. Settings in the run file's `model_transfer_nn` section; the families come from
  `model_transfer`.
- **Time:** on TRAIN_03_dev (up to 1,000 objects per class, one seed), the trees took about 3 hours on 2 cores and the
  GRU 28 minutes on a GPU (12 networks, 2.6 GB of GPU memory at most). Both grow with the number of objects and
  seeds.

A small drop means the classifier doesn't lean on one model's quirks; it doesn't prove good results on real data,
where every model can be wrong in the same way. Models that share most of their physics (the V19 and `-Templates`
sets start from the same observed spectra) make model-out folds easy, which is why family folds exist.

## T11: survey and model transfer together

```bash
elynx bench survey-model-transfer  # report in <out>/<name>/T11/
```

T8 holds out a survey and T10 holds out a family of models; T11 does both at once (issue
[#142](https://github.com/Rodot-/elynx/issues/142)). A classifier trained on the randomized surveys only, without
one family of a broad class, is tested on that family's objects as seen by a real survey. That's the closest elynx
gets to "real transients of a kind no model quite matches, seen by a survey not in training".

For each held-out real survey X (T8's list) and family F (T10's families; family-out folds only), four classifiers
are trained and tested on X's observations of F's test objects:

| Training surveys | All models | Family F left out |
|---|---|---|
| Real surveys except X | reference | T10 alone |
| Randomized surveys only | T8 alone | T11 |

- **Scores:** each cell's recall (the share of F's objects put in the right broad class); the drops from the
  reference (`drop_t10`, `drop_t8`, `drop_t11`); and `interaction` = drop_t11 − drop_t8 − drop_t10. Above 0, the
  two effects make each other worse; below 0, they overlap (for example, randomized surveys also soften the missing
  family). `false_in_*`: the share of X's objects of other broad classes put in F's class, so a classifier
  that calls nearly everything one class can't look good by recall alone. Also the balanced accuracy on X's other
  test objects, for the reference and T11 cells.
- **Model:** T8's wavelength-grid features and LightGBM, broad classes, 3 seeds. The randomized-only classifiers
  don't depend on X, so they're trained once per seed and shared.
- **Small cells:** a survey and family with fewer than `min_test` test objects (20 by default) are skipped and
  listed in the report. On TRAIN_03_dev the ground surveys (ZTF, ATLAS, SkyMapper, PS1) see few of these
  LSST-triggered objects, so most cells left are JWST's and Roman's.
- **Settings:** the run file's `survey_model_transfer` section. Held-out surveys default to T8's list
  (`surveys.held_out`) and families to T10's (`model_transfer.families`).
- **Time:** on TRAIN_03_dev (T8's features already computed, 3 seeds, 16 cores) it took 17 minutes. A cell can pass
  `min_test` in some seeds and not others; its `seeds` column says in how many it was scored.
- **ELAsTiCC's objects** ([#164](https://github.com/Rodot-/elynx/issues/164)): with `elasticc: true` (the
  default) and the ELAsTiCC dataset in `tests.elasticc`, ELAsTiCC's LSST light curves of the models elynx shares
  with it are one more test set, listed as `ELASTICC`. Their features are T8's, computed once
  (`survey_features_elasticc.parquet`, up to `surveys.per_class` objects per ELAsTiCC class). No ELAsTiCC object
  is trained on, so every one is tested in every seed. LSST is in training, so this tests a simulation elynx
  didn't make, not a survey it never saw: `ref` and `t10` are trained on all real surveys. Only families with a
  model ELAsTiCC has get a cell (for example SALT through SNIa-SALT2, V19, Templates, MOSFIT and POSSIS through
  KN_B19).

  **Results on TRAIN_03_dev (3 seeds, 18 minutes).** Four families had ELAsTiCC objects (about 9,000 in all):
  SALT (SNIa), V19 (SNII and SNIbc) and Templates (SNIbc). Nugent and redback have none.

  | Family | recall_ref | recall_t10 | recall_t8 | recall_t11 |
  |---|---|---|---|---|
  | SALT (SNIa) | 0.29 | 0.22 | 0.73 | 0.61 |
  | V19 (SNII) | 0.41 | 0.39 | 0.27 | 0.27 |
  | V19 (SNIbc) | 0.47 | 0.34 | 0.16 | 0.09 |
  | Templates (SNIbc) | 0.39 | 0.34 | 0.09 | 0.07 |

  - Even the reference classifier gets fewer than half of ELAsTiCC's objects right, so ELAsTiCC's light curves
    differ from elynx's more than any one held-out survey does.
  - Averaged over the four families, leaving the family out costs 0.07, using randomized surveys only costs 0.08
    and both together cost 0.13. The `interaction` is about 0 (−0.02), so the two losses add up.
  - SNIa are the exception: the classifiers trained on randomized surveys find many more of ELAsTiCC's SNIa
    (0.73 against 0.29). They also put more of the other classes' objects in SNIa (`false_in_t8` 0.34 against
    0.08), so part of this gain comes from calling more objects SNIa.

### T11 with T8's network

```bash
elynx bench survey-model-transfer-nn  # report in <out>/<name>/T11nn/
```

The same four cells, with T8's network (a GRU that gets each band as its wavelength and width) in place of
LightGBM ([#163](https://github.com/Rodot-/elynx/issues/163)). It uses T8's export and split, broad classes,
3 seeds. The report has the same columns as T11's, so the two compare row by row.

- **Held-out surveys:** JWST and Roman by default, the only ones with enough test objects per family on
  TRAIN_03_dev. On a larger dataset, add more in `survey_model_transfer_nn.held_out`.
- **Training settings** come from `surveys_nn` (epochs, batch size, GPU memory); the
  `survey_model_transfer_nn` section sets the surveys, families, seeds and `min_test`.
- **Not included:** ELAsTiCC's objects. The network reads T8's export of elynx objects, so ELAsTiCC would need
  an export of its own.
- **Time:** 2 hours on TRAIN_03_dev (7 families, 2 surveys, 3 seeds; 8 GB of GPU memory).

**Results on TRAIN_03_dev, compared with the trees (means over the 7 families):**

| Held out | Classifier | recall_ref | recall_t8 | recall_t11 | others_bacc_ref | others_bacc_t11 |
|---|---|---|---|---|---|---|
| JWST | trees | 0.40 | 0.20 | 0.14 | 0.17 | 0.20 |
| JWST | network | 0.13 | 0.22 | 0.24 | 0.15 | 0.20 |
| Roman | trees | 0.40 | 0.36 | 0.31 | 0.16 | 0.37 |
| Roman | network | 0.17 | 0.40 | 0.23 | 0.38 | 0.65 |

- **Randomized surveys help the network more.** Trained on randomized surveys only and without the family, the
  network sorts Roman's other objects into broad classes far better than the trees do (balanced accuracy 0.65
  against 0.37).
- **But the network misses the left-out family more often.** Leaving the family out costs the network 0.17 of
  recall on Roman (0.40 to 0.23) and the trees 0.05.
- **The network's reference is weak.** Trained on the real surveys except the held-out one (all optical, apart
  from Euclid), it finds few of JWST's and Roman's objects. The trees' higher `recall_ref` comes partly from
  calling many objects that class (`false_in_ref` up to 0.5). So the drops and the `interaction` say little
  here: compare the `t11` cells directly.
- **JWST stays hard for both:** about 0.2 balanced accuracy, with or without the family.

## T12: host pictures

```bash
elynx bench host-images        # report in <out>/<name>/T12/
```

Does a picture of the host galaxy help a classifier, beyond the host's catalogue values (issue
[#138](https://github.com/Rodot-/elynx/issues/138))? ELAsTiCC has no host pictures, so T12 is inside elynx, like
T8 and T10. It needs the dataset's host pictures (`elynx add-host-images`), and for T12b its real survey stamps
(`elynx add-real-host-images`).

- **Objects:** T3's elynx objects, with LSST points and the catalogue values ELAsTiCC also has (host photo-z,
  magnitudes, separation). Train 70%, validation 10% and test 20%, **grouped by host picture**: a look-alike
  HST picture can serve several hosts, and no picture is in two parts.
- **Three versions, same test objects:** `lc` (T4's GRU on the light curve), `lc+cat` (plus the catalogue
  values) and `lc+cat+img` (plus a small convolutional network on the host's simulated LSST g, r, i reference
  image, 32 × 32 pixels, drawn for each batch on the GPU). Pictures are centred on the transient and turned and
  flipped at random while training.
- **Scaling:** each picture is divided by its own noise (`asinh(image / 3σ) / 3`, σ measured on the stamp's
  edge), so the network sees shapes and colours. The brightness is in the catalogue values.
- **T12b, simulated against real pictures:** `lc+cat+img` is trained with simulated DECam g, r, z pictures
  (the Legacy Surveys DR10 south is DECam data), then the same test objects are scored twice: with simulated
  pictures and with the real Legacy Surveys stamp of their host. Only objects with a good real stamp (90% of
  its pixels usable in every band) count. A lower score with real stamps means the simulated pictures differ
  from real ones in a way the network uses. It's the only test here against real data.
- **Settings:** `host_pictures` in the run file (survey and bands, picture size, the T12b survey and real
  source, seeds, training settings).

**Results on TRAIN_03_dev (3 seeds, 24 minutes on the GPU).** Balanced accuracy on the same test objects (about
5,400 at the broad level and 2,800 at the fine level), as the mean ± spread over seeds:

| Level | `lc` | `lc+cat` | `lc+cat+img` |
|---|---|---|---|
| Broad | 0.62 ± 0.05 | 0.72 ± 0.02 | 0.69 ± 0.02 |
| Fine | 0.42 ± 0.02 | 0.45 ± 0.02 | 0.50 ± 0.04 |

- The catalogue values help at both levels (+0.11 broad, +0.03 fine).
- The picture helps at the fine level (+0.05, about two spreads) but not at the broad level (−0.03). Telling apart
  classes within a broad class (for example SNIb from SNIc) seems to use the host's look, but sorting the broad
  classes doesn't. With 3 seeds on TRAIN_03_dev both differences are small; ELYNX_FULL_01 will tell.

T12b, the DECam network scored on the same objects with simulated and with real Legacy Surveys pictures:

| Level | Simulated pictures | Real pictures |
|---|---|---|
| Broad | 0.72 ± 0.01 | 0.71 ± <0.01 |
| Fine | 0.48 ± 0.04 | 0.46 ± 0.03 |

Real pictures cost 0.01 to 0.02, less than the spread over seeds, so on this test a network trained on elynx's
simulated host pictures works about as well on real ones.

## T13: 4MOST spectra

```bash
elynx bench spectra            # report in <out>/<name>/T13/
```

How much does one classification spectrum help (issue [#138](https://github.com/Rodot-/elynx/issues/138))?
ELAsTiCC has no spectra, so T13 is inside elynx, like T8, T10 and T12. It needs spectra in the training set
({doc}`spectra`: `spectra:` in its run file, or `elynx add-spectra`).

- **Objects:** T3's elynx objects that have a 4MOST spectrum, split per class into train 70%, validation 10% and
  test 20%. With TiDES-like selection (a random 4MOST visit while the object waits in the queue) that's about 8%
  of objects, mostly bright and nearby ones, so some classes have only a few test objects.
- **Three versions, same test objects, each with its TiDES-like spectrum:** `lc` (T4's GRU on the LSST light
  curve), `spec` (a small 1D convolutional network on the spectrum) and `lc+spec` (both, joined before the
  classifier).
- **Spectrum inputs:** bins summed three at a time (45 Å, 95 bins), then two rows: the flux divided by its own
  typical size, and the signal-to-noise per bin (`asinh(flux / error) / 3`). The typical size (brightness) is a
  third input.
- **More training spectra (`more`):** a second copy of the dataset where every object TiDES picks is observed
  (`elynx add-spectra --visits all`). The second training set adds the training objects whose only spectrum is in
  that copy. Validation and test always use the TiDES-like spectra, so the difference shows what extra training
  spectra are worth. The copy only needs its small files: its light curves can be links to the original's.
- **By S/N:** scores in bins of the test spectrum's `SPEC_SNR15` (TiDES counts 5 or more as classifiable).
- **Redshift:** for the same test objects, the host photo-z error against the redshift from a classifiable
  spectrum (`SPEC_Z`).
- **Settings:** `spectra` in the run file (`more`, seeds, training settings). Five seeds by default, because few
  objects have a spectrum and each run takes seconds.

**Results on TRAIN_03_dev (5 seeds, 3 minutes on the GPU).** 4,572 objects have a spectrum in either set; 461 test
objects have a TiDES-like one (451 at the broad level and 241 at the fine level are in classes scored there).
Balanced accuracy, mean ± spread over seeds:

| Level | Training spectra | `lc` | `spec` | `lc+spec` |
|---|---|---|---|---|
| Broad | TiDES-like | 0.31 ± 0.08 | 0.26 ± 0.03 | 0.51 ± 0.02 |
| Broad | + more | 0.44 ± 0.03 | 0.20 ± 0.02 | 0.48 ± 0.06 |
| Fine | TiDES-like | 0.14 ± 0.02 | 0.14 ± 0.03 | 0.26 ± 0.07 |
| Fine | + more | 0.18 ± 0.05 | 0.16 ± 0.05 | 0.25 ± 0.04 |

- **The spectrum helps a lot alongside the light curve:** +0.20 at the broad level and +0.12 at the fine level.
  The gain grows with the spectrum's S/N: at the broad level from +0.14 below S/N 3 to +0.23 above 10.
- **The spectrum alone is weak** (0.26 broad). The small network learns from about 1,600 spectra, and many are
  dominated by host light. Some classes are easy from it: SNIa-91bg (recall 0.74 from the spectrum alone, 0.01
  from the light curve), TDE (0.71).
- **More training spectra don't help the spectrum:** they help `lc` (more training objects: +0.13 broad), but
  `spec` and `lc+spec` stay the same or drop. The extra spectra are taken 2 days after TiDES picks an object,
  so they are a little earlier (median 3 rest-frame days after peak, against 6 for TiDES-like ones) and may look
  different from the test spectra. Why they don't help is not yet known.
- **All scores are low** because only objects with a spectrum are used (about 1,600 for training). T4, trained
  on every object, does much better on the light curve alone. The comparison between versions is what this test
  is for. ELYNX_FULL_01 will have about 7 times as many objects.
- **Redshift:** for the 461 test objects, the host photo-z is off by a median of 0.021 (1 + z), with 15% off by
  more than 0.15. The 78% with a classifiable spectrum have a median error of 0.004 (1 + z) and no outliers.

## T14: real ZTF transients

```bash
python scripts/fetch_ztf_bts.py                                   # once: about 6 hours, 32 MB
elynx generate -c configs/runs/ztf_bts_dev.yaml --output-dir $ELYNX_OUTPUT_DIR/ELYNX_ZTFBTS_dev
elynx bench real-ztf                                              # report in <out>/<name>/T14/
```

Every other test stays inside simulations. T14 asks how classifiers trained only on elynx do on real transients
(issue [#143](https://github.com/Rodot-/elynx/issues/143)).

- **Real objects:** the ZTF Bright Transient Survey ([Fremling et al. 2020](#ref-fremling2020),
  [Perley et al. 2020](#ref-perley2020)): every transient that peaked at 19 mag or brighter and passes the BTS
  purity and quality cuts, classified from a spectrum. Their ZTF alert light curves (g, r and i detections, plus the
  limits of non-detections) come from ALeRCE's public API, from 100 days before the BTS peak to 250 days after.
  7,149 of the 7,171 objects have a class elynx models; novae, LBVs, Ca-rich transients and "other" don't.
- **Matching classes:** each BTS class is matched to an elynx model of the same kind, and its broad class is the
  label. Broad classes with fewer than 20 real objects (`min_real`) are left out of training and both tests, so
  the simulated and real scores cover the same classes: SNIa, SNII, SNIbc, SNIa-91bg, SNIax, SLSN, SLSN-II and TDE.
- **The simulated ZTF sample:** ZTF sees few of the LSST-triggered objects in the benchmark dataset, so a separate
  ZTF-only, ZTF-triggered sample is made (`configs/runs/ztf_bts_dev.yaml`: 600 objects per class, northern sky).
  The benchmark applies the same 19 mag cut. For the paper, `configs/runs/ztf_bts.yaml` makes ELYNX_ZTFBTS_01 to
  go with ELYNX_FULL_01: 1,000 per class with ELYNX_FULL_01's physics (hosts, real/bogus scores, per-visit
  atmosphere, infrared tail); set `real_ztf.sim_dataset` to it.
- **Alert photometry, not forced photometry:** ZTF's forced-photometry service needs an account and an email per
  request, so the real light curves are the public alerts.
- **Alert-like light curves:** alerts give a non-detection only a limit, no flux. So in the simulated sample the
  flux of every point that isn't a detection is set to 0 too, as for the real objects, before computing features.
- **Three classifiers** (T8's wavelength-grid features, LightGBM, broad classes, 3 seeds): `ztf_sim` (trained on
  the simulated ZTF sample), `real_wo_ztf` (the benchmark dataset's real surveys except ZTF) and `randomized` (its
  randomized surveys only). Each is scored on `sim` (the simulated ZTF sample's test objects) and `real` (the BTS
  objects).

**Results with TRAIN_03_dev (balanced accuracy over the 8 classes; chance is 0.125):**

| Trained on | Simulated ZTF | Real ZTF (BTS) | Drop |
|---|---|---|---|
| Simulated ZTF | 0.34 | 0.23 | 0.10 |
| Real surveys except ZTF | 0.27 | 0.25 | 0.02 |
| Randomized surveys only | 0.30 | 0.26 | 0.04 |

- **The simulation-to-reality drop is real but modest:** 0.10 for the classifier trained on simulated ZTF itself.
- **Classifiers that never saw ZTF lose less,** and do slightly better on the real objects than the one trained on
  simulated ZTF. Training on many surveys seems to keep them from learning details of elynx's ZTF that real ZTF
  doesn't share.
- **By class:** SNe Ia are found best (recall 0.45-0.71 on real data, depending on the classifier). SNIax, SLSN-II
  and TDEs are mostly missed, in the simulations too.
- **Scores are low overall** because T8's grid features are simple and the simulated ZTF sample is small. Run on
  ELYNX_FULL_01 and with better classifiers, the absolute numbers will change; the drops are the result to watch.
- **Time:** about 20 minutes, once the features are made.

## Caveats

- elynx's transient classes use the same SED models as ELAsTiCC's, so these tests mostly measure
  differences in survey, cadence, noise, hosts and selection, not in the physics.
- ELAsTiCC is itself a simulation: good transfer to it is not proof of good transfer to real LSST data.
