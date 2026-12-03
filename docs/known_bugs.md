# Known bugs

Bugs in the code or in the finished datasets. Deliberate simplifications are in {doc}`limitations`;
fixes are in the {doc}`changelog`. Counts were measured on 2026-12-03.

## At a glance

| Bug | TRAIN_01 | TRAIN_02 | TRAIN_03 | Code |
|---|---|---|---|---|
| [NaN fluxes](#nan-fluxes) | 489 rows | 300 rows | removed | fixed (`8164e1d`) |
| [Errors too small where true flux is negative](#errors-too-small) | up to 54,809 rows | up to 259,510 rows | up to 229,033 rows | fixed (`8164e1d`) |
| [Models with negative flux](#negative-model-flux) | yes | yes | yes | **open** |
| [KN_B19 `SIM_T0`](#kn-b19-sim-t0) | affected | affected | correct | fixed (`7712728`) |
| [SNIIb counted twice](#sniib-counted-twice) | - | - | possible | **open** |
| [Same version number for different code](#same-version-number) | - | affected | affected | fixed from 0.1.0 on |

TRAIN_01 is frozen, and TRAIN_02 has not been patched.

(nan-fluxes)=
## NaN fluxes

A few rows have NaN `FLUXCAL` and `FLUXCALERR`. They can break model training.

* **Cause:** a strongly negative model flux gave a negative noise variance.
* **TRAIN_01:** 489 rows of 120 million: SNIa-SALT3 225, SNII-NMF 173, SNIb+HostXT_V19 75,
  SNIc+HostXT_V19 16. 478 are Roman and 11 are LSST.
* **TRAIN_02:** 300 rows of 129 million, all Roman: SNIa-SALT2 256, SNIa-SALT3 30, SNIb+HostXT_V19 9,
  SNIc+HostXT_V19 5.
* **TRAIN_03:** 270 Roman rows, removed on 2026-12-03 (list: `output/train_03_removed_nan_rows.csv`).
* **What to do:** skip rows where either column is NaN, e.g. `phot.dropna(subset=["FLUXCAL", "FLUXCALERR"])`.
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

Some templates give slightly negative flux, which is not physical. The main cause is thought to be
ultraviolet parts of templates that are poorly measured; this has not been studied in detail.

* **Affected classes:** KN_K17, SNII-NMF, SNIIb+HostXT_V19, SNIIn+HostXT_V19, SNIa-Lensed, SNIa-SALT2,
  SNIa-SALT3, SNIb+HostXT_V19, SNIc+HostXT_V19, SNIcBL+HostXT_V19.
* **Status:** open. The values are kept as the model gives them; `SIM_MAGOBS` is 99 there.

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

(same-version-number)=
## Same version number for different code

TRAIN_02 and TRAIN_03 both say `ELYNXVER = 0.1.0` but come from different commits (`c578d89` and
`608a269`). TRAIN_01's Parquet files have no version stamp.

* **What to do:** use `ELYNXGIT`.
* **Fixed:** from 0.1.0 on, releases are tagged and the version goes up with each one.

## Reporting a bug

Add a section here with: what is wrong, which datasets, what to do, and status. When fixing one, also add
a line to `CHANGELOG.md`.
