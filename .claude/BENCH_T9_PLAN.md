# Benchmark T9: unknown classes (open set), issue #88

## What exists
- `class_map.yaml` lists the 10 open-set ELAsTiCC classes (AGN, Cepheid, d-Sct, dwarf-nova, EB, Mdwarf-flare, RRL,
  3 microlensing). `bench features` already computes ELAsTiCC features for every class, open set included
  (`SHARED` empty), also for the T7 window cuts (`features_elasticc_30d.parquet`, ...).
- T3 (`classify.py`) trains the `transfer` classifier (elynx -> ELAsTiCC) but doesn't keep it. T4 (`sequence.py`)
  keeps the best weights only in memory. So T9 needs them saved, or trains its own copies.

## Plan (questions in the PR)
- New `elynx bench openset` (module `benchmarks/openset.py`), report in `<out>/<name>/T9/`.
- Scores per ELAsTiCC object (known = the 22 shared classes, unknown = the 10 open-set classes):
  - T3 model: highest class probability, entropy;
  - T4 networks: highest probability, entropy, distance in the embedding to the nearest training-class centre;
  - isolation forest (300 trees) trained on elynx's features (T0 set).
- Metrics per score: AUC (unknown vs known), share of unknowns caught when 95% of known objects pass; and which
  elynx class each unknown class is most often put in (confusion table).
- Full light curves and the 30-day cut (T7 windows).
- Docs: benchmarks page section "T9", CHANGELOG, roadmap; tests on small fake features.

## Decisions (Rodot-, PR #137, 2026-12-20)
- All three suggestions: T3/T4 save their models (first seed); pilot on TRAIN_03_dev now, TRAIN_04 later;
  babybunny's GPU within 4 GB. Benchmark variants with spectra and host images: issue #138.

## Done
- `benchmarks/openset.py`, `elynx bench openset`; `classify.save_models`, `sequence.save_models`; networks get
  `embed()` (same outputs as before); tests in `test_benchmarks.py`; docs section "T9: unknown classes".
