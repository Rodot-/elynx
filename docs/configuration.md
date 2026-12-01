# Configuration

Settings are merged in this order (later wins): `configs/default.yaml` -> run file
(`--config configs/runs/*.yaml`) -> command-line options (`--n`, `--zmax`, ..., `--set key=value`).

```{literalinclude} ../configs/default.yaml
:language: yaml
```

Run files provided:

* `configs/runs/test_100.yaml` - 100 objects per transient class into `output/`.
* `configs/runs/final_10k.yaml` - 10,000 per class into `/media/rodot/NVMe/SimulatedLightCurves`.
* `configs/runs/example_snia_rubin_lowz.yaml` - 400 SNe Ia, Rubin only, 0.1 < z < 0.5.

Survey settings are in `configs/surveys/*.yaml` and can be overridden per run with
`survey_overrides`, e.g. `survey_overrides: {ps1: {mode: mds}, roman: {tier_weights: {deep: 1}}}`.
