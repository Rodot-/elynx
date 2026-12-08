# SELDON compatibility (issue #10)

Source read: skai-institute/seldon at 4d4b907 (BSD-3-Clause), `TAE/datasets/lightcurve_dataloader2.py`
(`FlexibleLightCurveDataLoader`), `TAE/datasets/lightcurve_preprocessor.py` (`LightCurvePreprocessor`, the item
format it uses), `TAE/datasets/lightcurve_dataset.py` (`enhanced_collate_fn`, the batch format), and the band and
class maps (`utils.py`, `bandpasses.py`, `elasticc_utils.py`).

## 1. `scripts/to_seldon_parquet.py`

A dataset directory -> one Parquet file that `FlexibleLightCurveDataLoader(mode="parquet")` reads unchanged:
one row per object; list columns `MJD`, `FLUXCAL`, `FLUXCALERR`, `BAND`, `PHOTFLAG`; scalar columns
`ELASTICC_class` (model name), `REDSHIFT_FINAL`, `REDSHIFT_FINAL_ERR`, `SNID`.

- PHOTFLAG bits as SELDON reads them: 4096 detection, 2048 first detection, 1024 saturated.
- Bands: SELDON's default map knows `ugrizy`, Roman `F062`..`F213` and JWST NIRCam names. Several surveys share
  `g`, `r`, ... and some bands (Euclid, made-up surveys) are not in it. Options: plain names (default map; surveys
  outside it are left out or refused), or `SURVEY:band` names plus a band-index JSON to pass as `band_index_map`.
- Options: surveys, classes, chunked writing (TRAIN_03 is large).

## 2. `elynx_data.seldon`: a drop-in data module

Same methods as `FlexibleLightCurveDataLoader` (`setup`, `train/val/test_dataloader`) and the same batch keys,
shapes and dtypes as `enhanced_collate_fn` over `LightCurvePreprocessor` items, but built on `elynx_data` exports,
loaders, balancing and augmentations. SELDON's own augmentations, scaling and transforms are not reimplemented
(issue: not required).

## Checks
- A converted file loads with SELDON's own code path (load_data logic copied into a test, or SELDON installed in
  a scratch environment if its dependencies allow).
- Batches from the wrapper have exactly the keys, shapes and dtypes of a SELDON batch for the same settings.

## Status (2026-12-08, main machine)

Built: `scripts/to_seldon_parquet.py`, `elynx_data.seldon.SeldonDataModule`, `packages/elynx_data/tests/test_seldon.py`
(11 tests), docs section "Using the data with SELDON" in docs/training_data.md.

Checks against SELDON's own code (repo tarball at 4d4b907 in the scratchpad, `lightning` and `omegaconf` stubbed,
since neither is installed here):
- Converted files (LSST with plain bands; all surveys with `--band-names survey` + the band map) load with
  `FlexibleLightCurveDataLoader(mode="parquet", include_meta_data=True, include_non_detections=True)` and give batches.
  All of TRAIN_03 LSST (200,002 objects, 28.7 M points, 804 MB, 85 s / 1.8 GB to write) loads in 32 s / 5.5 GB;
  117,923 objects have >= 5 detections.
- Batch structure: SELDON batch vs SeldonDataModule batch, same settings: every key, shape, dtype and list type
  equal, with and without meta data.
- Values: the same light curves through SELDON's LightCurvePreprocessor + enhanced_collate_fn (FullSample, no
  resampling) and through SeldonDataModule.to_seldon: every tensor equal (rtol 1e-5); the flux scale differs only
  in float32 vs float64.
Notes: SELDON's class mapping only knows ELAsTiCC model names (others pass through); use column_map
{"class": "class"} for our broad classes. `min_points` counts points in our module, detections in SELDON.
