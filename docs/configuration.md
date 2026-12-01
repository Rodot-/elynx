# Configuration

Settings are merged in this order (later wins): `configs/default.yaml` -> run file
(`--config configs/runs/*.yaml`) -> command-line options (`--n`, `--zmax`, ..., `--set key=value`).

```{literalinclude} ../configs/default.yaml
:language: yaml
```

The most important settings:

| Key | Default | Meaning |
|---|---|---|
| `n_per_class` | 100 | objects per class after the trigger |
| `surveys` | `[rubin, ztf, ps1, roman]` | surveys to simulate; the first defines the time axis |
| `trigger.surveys` | `[LSST]` | surveys allowed to trigger (`any` for all) |
| `redshift.min/max` | 0 / 4 | redshift range (uniform) |
| `redshift.zmax_cut` | true | truncate at the class's detectability limit |
| `window.pre/post_detection_days` | null | keep only observations around the detections |
| `truth.grid_step_days` | 0.5 | step of the true-flux grid |
| `format` | both | `fits`, `parquet` or `both` |
| `jobs` | 8 | worker processes (max 16) |

Run files provided:

* `configs/runs/test_100.yaml` - 100 objects per transient class into `output/`.
* `configs/runs/final_10k.yaml` - 10,000 per class into `/media/rodot/NVMe/SimulatedLightCurves`.
* `configs/runs/example_snia_rubin_lowz.yaml` - 400 SNe Ia, Rubin only, 0.1 < z < 0.5.

Survey settings are in `configs/surveys/*.yaml` and can be overridden per run with
`survey_overrides`, e.g. `survey_overrides: {ps1: {mode: mds}, roman: {tier_weights: {deep: 1}}}`.
