# tests

Tests for `elynx_data`. Run `pytest` in `packages/elynx_data`.

| File | Tests |
|---|---|
| `conftest.py` | small made-up datasets in the elynx folder layout |
| `test_phase1.py` | catalog, class maps, splits (no overlap, same result for the same seed, template handling) |
| `test_phase2.py` | prepare, export, reading back, shortening, anchors, shortcut check |
| `test_real_datasets.py` | the same on TRAIN_01-03 (`pytest -m slow`) |
