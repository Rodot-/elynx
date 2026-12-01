# Quick start

```bash
conda activate ./env                     # project environment (see Installation)

elynx list-classes                       # available classes (GENTYPE, classId, model type)
elynx list-surveys

# 400 SNe Ia, Rubin only, 0.1 < z < 0.5
elynx generate --class SNIa-SALT3 --n 400 --surveys rubin --zmin 0.1 --zmax 0.5 --genversion MY_SNIA

# keep only observations from 30 days before the first detection to 60 days after the last
elynx generate --class SNII-NMF --n 200 --pre-detection-days 30 --post-detection-days 60

# accept objects detected by any survey instead of LSST only (Roman-dominated selection)
elynx generate --class SNIa-SALT3 --n 100 --trigger-surveys any

# the predefined test (100 per class) and final (10,000 per class) datasets
elynx generate --config configs/runs/test_100.yaml
elynx generate --config configs/runs/final_10k.yaml

# summarise and plot
elynx inspect output/ELYNX_TEST_100
elynx plot output/ELYNX_TEST_100/ELYNX_TEST_100_SNIa-SALT3 --snid 1
```

Any configuration value can also be overridden with `--set key.subkey=value`, e.g.
`--set trigger.min_detections=3 --set sky.min_abs_gal_lat=15`.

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

from elynx.io import expand_grid                  # compact grid -> one row per 0.5-day step
truth = expand_grid(grid[grid.SNID == snid])
```

The FITS files can be read with any SNANA-aware reader, e.g. `sncosmo.read_snana_fits(head, phot)`.
