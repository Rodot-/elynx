# Validation

## Test dataset (100 objects per class)

`configs/runs/test_100.yaml` was run with all four surveys and, at the time, an "any survey"
trigger (21 classes, 2,100 objects, 498 MB, about 45 minutes on 16 processes).

| Check | Result |
|---|---|
| Unit tests (`pytest`) | absolute calibration (m = M + mu - 2.5 log(1+z)), inverse-square law, truth grid vs. per-observation truth, pre/post windows, FITS/Parquet round trip |
| Survey depths (median single-epoch 5-sigma, r band; Roman F129) | LSST 24.1, ZTF 20.3, PS1 21.8 (synthetic), Roman 27.0 |
| Class luminosity functions | match the literature values the ELAsTiCC settings were tuned to (see {doc}`classes`) |
| Trigger fraction per survey | Roman 94-100%, LSST 7-39%, ZTF 0-14%, PS1 0-19% |

Because Roman sees every object (location-free), is the deepest survey and visits every 5 days,
an "any survey" trigger selects a Roman-dominated, high-redshift sample.  The default trigger
was therefore changed to **LSST**, which keeps the sample ELAsTiCC-like.  With the LSST trigger
the detectability limits agree closely with the redshift ranges ELAsTiCC2 used:

| Class | z_max (elynx, LSST trigger) | ELAsTiCC2 GENRANGE_REDSHIFT max |
|---|---|---|
| SNIa-SALT3 | 1.44 | 1.65 |
| SNII-Templates | 1.25 | 1.80 |
| KN_B19 | 0.26 | 0.28 |
| ILOT | 0.41 | 0.50 |
| SLSN-I | 4.0 | 3.95 |

Each dataset's per-class numbers are in its `A_MODEL_SUMMARY.TXT`.

## ELYNX_TRAIN_03 checks (2026-12-03)

| Check | Result |
|---|---|
| Objects per class (FITS and Parquet) vs. requested | all 40 classes match, 200,002 in total |
| Object IDs | all unique |
| LSST detections | at least 2 for every object |
| NaN `FLUXCAL` / `FLUXCALERR` | none (270 rows removed first, see {doc}`known_bugs`) |
| Compressed files | all intact |

## Example light curves

Points are measured fluxes (filled = detection), lines the half-day true-flux grid.

```{figure} _static/examples/snia_z1.81.png
:width: 100%

SN Ia at z = 1.81 (test run, any-survey trigger): too faint for LSST, ZTF and PS1, well measured
by the Roman deep tier.
```

```{figure} _static/examples/kn_b19_z0.07.png
:width: 100%

KN_B19 kilonova at z = 0.066: the peak falls in an LSST seasonal gap and between PS1 epochs;
only Roman's 5-day cadence catches it.  With the LSST trigger such objects are not kept.
```

```{figure} _static/examples/snii_v19.png
:width: 100%

SN II (V19 templates).
```
