# configs/runs
Every run needs `--output-dir DIR` (see docs/datasets.md).
- `test_100.yaml`: 100 per transient class (e.g. -o output/ELYNX_TEST_100)
- `final_10k.yaml`: ELYNX_TRAIN_01, 21 ELAsTiCC2 classes x 10,000, uniform z, 4 surveys (frozen)
- `train_02.yaml`: ELYNX_TRAIN_02, all classes, 200,000 objects split by expected rates, rate-based z, 6 surveys
- `train_03.yaml`: ELYNX_TRAIN_03, as TRAIN_02 with new objects, DECam from the start and the redback classes
  (the dataset was deleted on 2026-12-22, issue #168; ELYNX_TRAIN_03_dev is a subset of it)
- `training.yaml`: balanced preset for training data (tempered class sizes, mixed redshifts, one time span for all classes)
- `ztf_bts_dev.yaml`: ELYNX_ZTFBTS_dev, 600 per transient class seen and triggered by ZTF only, for the real-data
  benchmark T14 (issue #143)
- `ztf_bts.yaml`: ELYNX_ZTFBTS_01, the same with 1,000 per class and ELYNX_FULL_01's physics, for T14 in the paper
- `example_snia_rubin_lowz.yaml`: 400 SNe Ia, Rubin only, 0.1<z<0.5, 30/100-day windows
