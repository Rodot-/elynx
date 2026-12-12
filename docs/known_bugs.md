# Known bugs

Bugs in the code or in the finished datasets. Deliberate simplifications are in {doc}`limitations`;
fixes are in the {doc}`changelog`. Counts were measured on 2026-12-03.

`elynx_data` 0.1.0 has no known bugs. What to keep in mind when training is under "Things to know" in
{doc}`training_data`.

The SELDON tools (`scripts/to_seldon_parquet.py`, `scripts/make_seldon_config.py` and `elynx_data.seldon`, not yet
released) have no known bugs. Where they differ from SELDON's own loader on purpose (what `min_points` counts) is under
"Using the data with SELDON" in {doc}`training_data`. The two scripts were checked against SELDON's code at commit
`575c4d6`. The data module `elynx_data.seldon` follows SELDON's batch format at commit `4d4b907`: SELDON `575c4d6`
batches also have `redshift_error`, and with several views a copy of every key per view (`_g0`, `_v0`, ...), which the
module doesn't make yet (issue #42).

## At a glance

| Bug | TRAIN_01 | TRAIN_02 | TRAIN_03 | Code |
|---|---|---|---|---|
| [NaN fluxes](#nan-fluxes) | removed | removed | removed | fixed (`8164e1d`) |
| [Errors too small where true flux is negative](#errors-too-small) | up to 54,809 rows | up to 259,510 rows | up to 229,033 rows | fixed (`8164e1d`) |
| [Models with negative flux](#negative-model-flux) | yes | yes | yes | fixed from 0.2.0 on |
| [KN_B19 `SIM_T0`](#kn-b19-sim-t0) | affected | affected | correct | fixed (`7712728`) |
| [SNIIb counted twice](#sniib-counted-twice) | - | - | possible | **open** |
| [Parallel runs not repeatable](#parallel-runs) | affected | affected | affected | fixed from 0.2.1 on |
| [Same version number for different code](#same-version-number) | - | affected | affected | fixed from 0.1.0 on |
| [ZTF `delta_wave` has no effect](#ztf-delta-wave) | yes | yes | yes | documented; not changed |

The NaN rows were removed from all three datasets on 2026-12-03 (this is the only change to TRAIN_01, which is otherwise frozen).

(nan-fluxes)=
## NaN fluxes

A few rows had NaN `FLUXCAL` and `FLUXCALERR`. They can break model training.

* **Cause:** a strongly negative model flux gave a negative noise variance.
* **TRAIN_01:** 489 rows of 120 million: SNIa-SALT3 225, SNII-NMF 173, SNIb+HostXT_V19 75,
  SNIc+HostXT_V19 16. 478 are Roman and 11 are LSST.
* **TRAIN_02:** 300 rows of 129 million, all Roman: SNIa-SALT2 256, SNIa-SALT3 30, SNIb+HostXT_V19 9,
  SNIc+HostXT_V19 5.
* **TRAIN_03:** 270 Roman rows, removed on 2026-12-03 (list: `output/train_03_removed_nan_rows.csv`).
* **Status:** removed from all three datasets. The original files are in
  `$ELYNX_OUTPUT_DIR/BACKUP_NAN_FIX` (TRAIN_01 and TRAIN_02), and the removed rows are listed in
  `output/train_0N_removed_nan_rows.csv`.
  In the FITS files, the `MJD = -777` separator rows also have NaN fluxes; that is intended.

(errors-too-small)=
## Errors too small where the true flux is negative

Where `SIM_FLUXCAL_TRUE` is negative, the source lowered the noise variance instead of leaving it
alone. `FLUXCALERR` can then be too small. The effect is small for slightly negative fluxes.

* **Affected:** at most the rows counted above (every non-NaN row with a negative true flux), under
  0.3% of each dataset. Most are in SNII-NMF and, in TRAIN_02 and TRAIN_03, SNIa-SALT2.
* **What to do:** drop rows with `SIM_FLUXCAL_TRUE < 0` if this matters to you. New runs are correct.

(negative-model-flux)=
## Models with negative flux

Some models give negative flux, which is not physical. The negative values are already in the published
models; elynx passes them on (only the Nugent, Hsiao and redback models are clipped at zero).

* **SALT2 and SALT3:** long before peak, and in the ultraviolet. SALT2 is negative in 37% of a test grid below 2800 A.
* **SNII-NMF:** 383 of 384 templates, but only by tiny amounts (at most 0.06% of peak).
* **V19 templates:** 14 of 67, by at most 1.3% of peak.
* **Size of the effect in TRAIN_03:** 229,033 rows; 6,989 are below -1 sigma, 2,524 below -3 and 1,540 below -5.

* **Affected classes:** KN_K17, SNII-NMF, SNIIb+HostXT_V19, SNIIn+HostXT_V19, SNIa-Lensed, SNIa-SALT2,
  SNIa-SALT3, SNIb+HostXT_V19, SNIc+HostXT_V19, SNIcBL+HostXT_V19.
* **Status:** from version 0.2.0, new datasets set these values to zero (`negative_flux: zero`). TRAIN_01-03 keep
  them, with `SIM_MAGOBS` = 99. There, drop rows with `SIM_FLUXCAL_TRUE < 0` if needed.

(kn-b19-sim-t0)=
## KN_B19 `SIM_T0` is a temperature

In TRAIN_01 and TRAIN_02, the KN_B19 column `SIM_T0` holds the ejecta temperature (3000-9000 K)
instead of the explosion time. Light curves, `SIM_PEAKMJD` and all other columns are correct.

* **What to do:** use `SIM_PEAKMJD - peak_phase_B(template) * (1 + SIM_REDSHIFT_CMB)`, as `elynx add-survey` does.
* **Fixed:** from TRAIN_03 on, the temperature is `SIM_PAR_T0` and `SIM_T0` is the time.

(sniib-counted-twice)=
## SNIIb may be counted twice

In TRAIN_03, SNIIb-ShockCooling (1,669 objects) uses 5% of core-collapse SNe, about half of the SNIIb rate,
while SNIIb+HostXT_V19 (4,756 objects) already uses the full rate. The two together may be too common.

* **What to do:** reduce either class with `class_sizes.rate_factors`.
* **Status:** open. Other redback rates are also rough; see {doc}`classes`.

(parallel-runs)=
## Parallel runs are not exactly repeatable

With more than one worker, the first batches to finish are kept, so rerunning the same seed can keep different objects
(seen for TDE; one worker gives identical results). This slightly favours batches that run fast. The objects themselves are valid.

* **What to do:** for TRAIN_01-03, an exact repeat is not possible; rerunning gives different but equally valid objects.
* **Fixed in 0.2.1:** batches are now kept in the order they were started. The same seed gives the same objects with
  any number of workers, and an interrupted run continued with `--resume` matches an uninterrupted one
  (checked with 1, 4 and 16 workers; `tests/test_repeatable.py`).

(same-version-number)=
## Same version number for different code

TRAIN_02 and TRAIN_03 both say `ELYNXVER = 0.1.0` but come from different commits (`c578d89` and
`608a269`). TRAIN_01's Parquet files have no version stamp.

* **What to do:** use `ELYNXGIT`.
* **Fixed:** from 0.1.0 on, releases are tagged and the version goes up with each one.

## Reporting a bug

Add a section here with: what is wrong, which datasets, what to do, and status. When fixing one, also add
a line to `CHANGELOG.md`.

(ztf-delta-wave)=

## ZTF `delta_wave` has no effect

* **What:** `configs/surveys/ztf.yaml` sets `delta_wave: 10.0`, but LightCurveLynx's `Passband.from_sncosmo` doesn't
  pass it on, so the ZTF curves are always sampled every 5 Angstrom and not trimmed.
* **Effect:** none on the data's correctness: 5 Angstrom is finer than asked. The setting is just misleading.
* **Found:** 2026-12-06, while checking that a made-up copy of ZTF matches the built-in one.
* **Status:** not changed, because changing it would change ZTF fluxes slightly in new datasets. A made-up copy of ZTF
  must set `delta_wave: 5` and `trim_quantile: null` to match it exactly.
