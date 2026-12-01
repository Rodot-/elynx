# Command-line interface

```{eval-rst}
.. code-block:: text

   elynx generate        Generate light curves (see options below)
   elynx list-classes    List available classes
   elynx list-surveys    List available surveys
   elynx inspect DIR     Summarise a generated dataset
   elynx plot MODEL_DIR  Plot one object (data, true flux, half-day grid)
   elynx zmax            Compute/cache detectability limits
```

`elynx generate` options:

| Option | Meaning |
|---|---|
| `--config/-c FILE` | run YAML |
| `--class NAME` | class (repeatable); default from config (`transients`) |
| `--n N` | objects per class (after the trigger) |
| `--surveys rubin,ztf,ps1,roman` | surveys; first = reference time axis |
| `--zmin`, `--zmax` | redshift range (before the detectability cut) |
| `--no-zmax-cut` | disable the a-priori detectability cut |
| `--pre-detection-days`, `--post-detection-days` | observation window around detections |
| `--trigger-surveys LSST` / `any` / `LSST,ZTF` | surveys allowed to trigger (default `LSST`) |
| `--min-detections N` | detections needed for the trigger (default 2) |
| `--no-truegrid`, `--grid-step` | half-day truth grid controls |
| `--genversion`, `--output/-o`, `--format fits/parquet/both` | outputs |
| `--jobs` (<=16), `--batch-size`, `--seed` | execution |
| `--time-shift random/fixed`, `--ps1-mode 3pi/mds` | survey options |
| `--set key.sub=value` | any other configuration value |
| `-v` | verbose logging |

Other commands:

* `elynx inspect DIR` prints, per model, the number of objects, mean and maximum redshift and the
  fraction triggered by each survey, followed by `A_MODEL_SUMMARY.TXT`.
* `elynx plot MODEL_DIR [--snid ID] [--out FILE]` writes a PNG with one panel per survey.
* `elynx zmax [--class NAME] [--config FILE]` computes and caches the detectability limits.
