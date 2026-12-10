# tests

Tests for `elynx_data`. Run `pytest` in `packages/elynx_data`.

| File | Tests |
|---|---|
| `conftest.py` | small made-up datasets in the elynx folder layout (HEAD, PHOT and TRUEGRID), and shared test exports |
| `test_phase1.py` | catalog, class maps, splits (no overlap, same result for the same seed, template handling) |
| `test_phase2.py` | prepare, export, reading back, shortening, anchors, shortcut check, scaling numbers |
| `test_cards.py` | survey cards: built-in cards are valid, bad cards are caught, unit conversion, cards in an export |
| `test_phase3.py` | PyTorch loaders (match the files; same batches with workers, spawn, ranks; resume), batching by length, balancing, dropout, leave-one-survey-out, band tables, rest frame, targets, GPU batches, and a tiny test-only model that must learn |
| `test_phase4.py` | Parquet exports match safetensors exactly and are one row per object; several ranks (CPU processes with `gloo`) share the batches and train one model together |
| `test_phase5.py` | noiseless curves match the model that made them, host target, Parquet entries, interpolation and forecasting (hidden + visible = all points), early-time cuts, every augmentation, repeatable with workers, on the GPU, and a tiny model that learns to fill in hidden points |
| `test_phase6.py` | gaps, crops, runs of points, keeping bands or surveys, redshift augmentation, JEPA masks (no target point in the context), global and local views, repeatable and seeded views, very short light curves, ready-made loaders, GPU, speed with many views |
| `test_madeup.py` | made-up surveys: cards found in datasets and copied into exports, clashing cards refused, more than 63 surveys, balancing by survey groups, seeded survey splits, cross-survey loaders use only their surveys |
| `test_seldon.py` | SELDON: batches have SELDON's keys, shapes and dtypes, values match a copy of SELDON's default processing, hidden points only in the full curve, windows, band maps, `t_max="infer"`; the Parquet converter's columns, band choices and band map |
| `test_host_images.py` | host images: total light matches the host magnitude, size adds the survey blur, turns and object-centred images, noise gives the card depth, magnitudes between bands, CPU = GPU, the loader adds every survey and turns them all the same way, split groups; real survey stamps: pixels kept, brightness scaled by DMAG, object-centred windows, missing hosts and bands marked bad, the loader adds real images only |
| `test_real_datasets.py` | the same on TRAIN_01-03 (`pytest -m slow`) |
