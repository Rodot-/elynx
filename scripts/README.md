# scripts
- `download_data.sh [list]`: polite sequential resumable downloader (lists in data/download_list*.txt).
- `fetch_ztf_obslog.py`: ZTF per-exposure log from IRSA TAP (weekly chunks).
- `convert_possis.py`: converts the POSSIS kilonova grid to SNANA SIMSED format (KN_B19).
- `fetch_cosmos2020_hosts.py`: COSMOS2020 host library from IRSA TAP.
- `to_seldon_parquet.py DATASET... -o FILE [--surveys LSST|all] [--band-names plain|survey]`: one Parquet file that
  SELDON's `FlexibleLightCurveDataLoader(mode="parquet")` reads (see the docs page "Training data for PyTorch").
- `drop_nan_rows.py DATASET REMOVED.csv [--apply BACKUP_DIR]`: removes PHOT rows with NaN flux (used once on TRAIN_03); dry run by default.
- `fetch_host_image_sources.py {legacysurveys,panstarrs1,sdss,ztf}`: downloads the survey tiles covering the COSMOS hosts
  (one file at a time, resumable) into `ELYNX_HOST_IMAGE_SOURCES`, for `elynx add-real-host-images`.
