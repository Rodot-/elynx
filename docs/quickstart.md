# Quick start

```bash
conda activate ./env                     # project environment (see Installation)

elynx list-classes                       # available classes (GENTYPE, classId, model type)
elynx list-surveys

# 400 SNe Ia, Rubin only, 0.1 < z < 0.5 (every run names its output directory)
elynx generate --output-dir output/MY_SNIA --class SNIa-SALT3 --n 400 --surveys rubin --zmin 0.1 --zmax 0.5

# keep only observations from 30 days before the first detection to 60 days after the last
elynx generate -o output/IIP --class SNII-NMF --n 200 --pre-detection-days 30 --post-detection-days 60

# uniform instead of rate-based redshifts; per-class sizes
elynx generate -o output/MIX --class SNIa-SALT3 --class KN_B19 --n-class SNIa-SALT3=500 --n-class KN_B19=50 --zdist uniform

# add a class to an existing dataset later (marked as appended), or continue an interrupted run
elynx generate -o output/MIX --append --class SNIa-Lensed --n 100
elynx generate -o output/MIX --resume --class SNIa-SALT3 --class KN_B19 --n-class SNIa-SALT3=500 --n-class KN_B19=50 --zdist uniform

# expected yields and rate-based class sizes for a run file
elynx yields -c configs/runs/train_02.yaml

# predefined datasets; the big ones go in the folder named by ELYNX_OUTPUT_DIR (see Installation)
export ELYNX_OUTPUT_DIR=/path/to/big/disk
elynx generate -c configs/runs/test_100.yaml  -o output/ELYNX_TEST_100 --overwrite
elynx generate -c configs/runs/final_10k.yaml -o $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_01
elynx generate -c configs/runs/train_02.yaml  -o $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_02
elynx generate -c configs/runs/train_03.yaml  -o $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03

# summarise and plot
elynx inspect output/ELYNX_TEST_100
elynx plot output/ELYNX_TEST_100/ELYNX_TEST_100_SNIa-SALT3 --snid 1
```

Any configuration value can also be overridden with `--set key.subkey=value`, e.g.
`--set trigger.min_detections=3 --set sky.min_abs_gal_lat=15 --set survey_overrides.jwst.fraction=0.1`.

Reading the outputs in Python:

```python
import pandas as pd
d = "output/ELYNX_TEST_100/ELYNX_TEST_100_SNIa-SALT3/parquet/"
head = pd.read_parquet(d + "ELYNX_TEST_100_SNIa-SALT3-0001_HEAD.parquet")
phot = pd.read_parquet(d + "ELYNX_TEST_100_SNIa-SALT3-0001_PHOT.parquet")
grid = pd.read_parquet(d + "ELYNX_TEST_100_SNIa-SALT3-0001_TRUEGRID.parquet")

snid = head.SNID[0]
lc = phot[phot.SNID == snid]                      # observations, all surveys
lsst = lc[lc.SURVEY == "LSST"]

from elynx.io import expand_grid, read_provenance
truth = expand_grid(grid[grid.SNID == snid])      # compact grid -> one row per 0.5-day step
read_provenance(d + "ELYNX_TEST_100_SNIa-SALT3-0001_HEAD.parquet")   # run id, git commit, appended?
```

The FITS files can be read with any SNANA-aware reader, e.g. `sncosmo.read_snana_fits(head, phot)`.
