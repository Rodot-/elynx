# Configuration

Settings are merged in this order (later wins): `configs/default.yaml` -> run file
(`--config configs/runs/*.yaml`) -> command-line options (`--n`, `--zmax`, ..., `--set key=value`).

```{literalinclude} ../configs/default.yaml
:language: yaml
```

## Every setting

Each run-file setting, with its default. This table is made from `configs/schema.yaml` when the
docs are built, the same list the dashboard's run builder uses (see {doc}`dashboard`). `elynx.schema.check`
finds unknown settings (usually typos) and wrong values in a run file. The data folder is given with
`--output-dir` (see {doc}`datasets`).

<!-- settings-table -->

## Run files

Run files provided:

* `configs/runs/test_100.yaml` - 100 objects per transient class.
* `configs/runs/final_10k.yaml` - ELYNX_TRAIN_01: 21 ELAsTiCC2 classes x 10,000, uniform z, 4 surveys.
* `configs/runs/train_02.yaml` - ELYNX_TRAIN_02: 32 classes, 200,000 objects split by rate,
  rate-based z, 6 surveys.
* `configs/runs/train_03.yaml` - ELYNX_TRAIN_03: all 40 classes, 200,000 objects split by rate, 7 surveys
  (deleted 2026-12-22; TRAIN_03_dev is a subset of it).
* `configs/runs/example_snia_rubin_lowz.yaml` - 400 SNe Ia, Rubin only, 0.1 < z < 0.5.
* `configs/runs/training.yaml` - settings for data made to train models: tempered class sizes,
  12 surveys, 4MOST spectra and host effects.

Run files saved from the dashboard's run builder go to `$ELYNX_OUTPUT_DIR/run_files/` by default (any
folder can be chosen), so they don't show up as changes in the git repository.

Survey settings are in `configs/surveys/*.yaml` and can be overridden per run with
`survey_overrides`, e.g. `survey_overrides: {ps1: {mode: mds}, roman: {tier_weights: {deep: 1}},
jwst: {fraction: 0.1, delays_days: [10, 40]}, euclid: {wide_coverage_fraction: 0.3}}`.
