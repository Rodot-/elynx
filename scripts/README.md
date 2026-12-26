# scripts
- `download_data.sh [list]`: polite sequential resumable downloader (lists in data/download_list*.txt).
- `fetch_ztf_obslog.py`: ZTF per-exposure log from IRSA TAP (weekly chunks).
- `fetch_ztf_bts.py`: the ZTF Bright Transient Survey catalogue and each object's ZTF alert light curve from ALeRCE,
  one request at a time (about 6 hours), for benchmark T14 (issue #143).
- `convert_possis.py`: converts the POSSIS kilonova grid to SNANA SIMSED format (KN_B19).
- `fetch_cosmos2020_hosts.py`: COSMOS2020 host library from IRSA TAP.
- `fetch_lephare_bc03.py`: COSMOS2020's LePhare BC03 templates and dust laws (LePhare data repository, one pinned
  commit, 55 MB) and each host's LePhare best-fit values (IRSA, same rows and stripes as the host library), for
  host spectra with `hosts.sed_model: lephare` (#115).
- `fit_host_seds_lephare.py`: rebuilds each host's LePhare best fit and fits its brightness to the photometry;
  writes `hosts/cosmos2020_lephare_seds.parquet` and a per-band residual table (#115).
- `fetch_atmosphere.py`: the Rubin standard atmosphere and Gemini's ATRAN near-infrared curves (Cerro Pachón) for
  made-up ground surveys with an atmosphere, into `data/passbands/atmosphere/` (about 2 MB).
- `build_late_ir_shapes.py`: the late-phase infrared shapes (`sed_extension.late_shape`) from public JWST NIRSpec
  spectra of SN 2021aefx, SN 2022acko, SN 2023ixf and SN 2024ggi (issue #124)
- `fetch_star_spectrum.py`: the Sun's CALSPEC spectrum, the G star that per-visit atmospheres are calibrated on
  (issue #57), into `data/stars/` (1.2 MB).
- `fetch_cosmos2020_restframe.py`: EAZY rest-frame U, V, J for the COSMOS2020 host library (same rows and stripes,
  16 requests), into `$ELYNX_DATA_DIR/hosts/cosmos2020_restframe.parquet`; used by the `psb_boost` host option.
- `fetch_sndata_root.py`: SNANA's public data folder from Zenodo (CC-BY-4.0, 2.6 GB, one request); unpacks the
  detection-efficiency and weak-lensing files into `$ELYNX_DATA_DIR/sndata_root/extracted/` (issues #31, #38).
- `fetch_plasticc_searcheff.py`: PLAsTiCC's LSST detection efficiency vs. S/N, trigger logic and spectroscopic /
  host-redshift efficiencies from Zenodo (CC-BY-4.0, about 3 kB), into `$ELYNX_DATA_DIR/plasticc_searcheff/` (issue #38).
- `to_seldon_parquet.py DATASET... -o FILE [--surveys LSST|all] [--band-names plain|survey]`: one Parquet file that
  SELDON's `FlexibleLightCurveDataLoader(mode="parquet")` reads (see the docs page "Training data for PyTorch").
- `drop_nan_rows.py DATASET REMOVED.csv [--apply BACKUP_DIR]`: removes PHOT rows with NaN flux (used once on TRAIN_03); dry run by default.
- `fetch_host_image_sources.py {legacysurveys,panstarrs1,sdss,ztf,jwst}`: downloads the survey tiles covering the COSMOS hosts
  (one file at a time, resumable) into `ELYNX_HOST_IMAGE_SOURCES`, for `elynx add-real-host-images`.
- `make_docs_figures.py DATASET [--out docs/_static/intro]`: the example figures of the docs' Introduction page (needs a
  dataset with made-up surveys and host images, such as ELYNX_TRAIN_03_dev; only reads it).
