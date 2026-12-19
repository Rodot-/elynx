# Configuration

Settings are merged in this order (later wins): `configs/default.yaml` -> run file
(`--config configs/runs/*.yaml`) -> command-line options (`--n`, `--zmax`, ..., `--set key=value`).

```{literalinclude} ../configs/default.yaml
:language: yaml
```

The most important settings:

| Key | Default | Meaning |
|---|---|---|
| `output_dir` | (required, `--output-dir`) | dataset directory; see {doc}`datasets` |
| `class_sizes.mode` | `rate` | `rate`: split `n_total` (200,000) by expected observed yields (>= `min_per_class` = 100); `fixed`: `n_per_class` each |
| `class_sizes.per_class` | `{}` | explicit sizes for some classes |
| `class_sizes.rate_factors` | `{}` | multiply a class's expected yield, e.g. `{SLSN-I: 0.5}` (see {doc}`rates`) |
| `n_per_class` | 100 | objects per class in `fixed` mode |
| `surveys` | `[rubin, ztf, ps1, roman, euclid, decam, jwst]` | surveys to simulate; the first defines the time axis |
| `trigger.surveys` | `[LSST]` | surveys allowed to trigger (`any` for all) |
| `host_noise` | false | noise from the host's light under the transient, every survey (see {doc}`hosts`) |
| `weak_lensing.map` | off | weak-lensing map: `PLANCKCOSMO`, `MICECAT` or a file (see {doc}`simulation`) |
| `sed_extension` | off | `true` or `{index: 2, max_wavelength: null}`: extend each model's spectrum past its red edge so infrared bands are kept, and flag those points (`SIM_SEDEXT`; see {doc}`simulation`) |
| `peculiar_velocity.sigma` | off | spread of line-of-sight peculiar velocities [km/s] (ELAsTiCC: 300; see {doc}`simulation`) |
| `redshift.distribution` | `rate` | `rate`, `uniform` or `rate_weighted_uniform` (see {doc}`rates`) |
| `redshift.min/max` | 0 / 4 | redshift range |
| `redshift.zmax_cut` | true | truncate at the class's detectability limit |
| `window.pre/post_detection_days` | null | keep only observations around the detections |
| `negative_flux` | `zero` | `zero`: negative model fluxes become 0; `keep`: as the model gives them (TRAIN_01-03) |
| `truth.grid_step_days` | 0.5 | step of the true-flux grid |
| `format` | both | `fits`, `parquet` or `both` |
| `jobs` | 8 | worker processes (max 16) |
| `niceness` | 10 | CPU priority of data-making commands, 0 (normal) to 19 (lowest); see {doc}`cli` |

Run files provided:

* `configs/runs/test_100.yaml` - 100 objects per transient class.
* `configs/runs/final_10k.yaml` - ELYNX_TRAIN_01: 21 ELAsTiCC2 classes x 10,000, uniform z, 4 surveys.
* `configs/runs/train_02.yaml` - ELYNX_TRAIN_02: 32 classes, 200,000 objects split by rate,
  rate-based z, 6 surveys.
* `configs/runs/train_03.yaml` - ELYNX_TRAIN_03: all 40 classes, 200,000 objects split by rate, 7 surveys.
* `configs/runs/example_snia_rubin_lowz.yaml` - 400 SNe Ia, Rubin only, 0.1 < z < 0.5.

Survey settings are in `configs/surveys/*.yaml` and can be overridden per run with
`survey_overrides`, e.g. `survey_overrides: {ps1: {mode: mds}, roman: {tier_weights: {deep: 1}},
jwst: {fraction: 0.1, delays_days: [10, 40]}, euclid: {wide_coverage_fraction: 0.3}}`.
