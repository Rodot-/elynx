# Benchmarks

Do models trained on elynx data work on other data? The benchmarks answer this with small models trained
on an elynx dataset and tested on ELAsTiCC's training set (another LSST simulation) and on surveys left out
of training. The plan is issue [#79](https://github.com/Rodot-/elynx/issues/79); each test has its own
issue. This page describes the shared tools (T0, issue [#80](https://github.com/Rodot-/elynx/issues/80)).
The tests themselves will be added here as they are built.

## Setting up

1. Install `elynx_data` with the benchmark extras: `pip install -e packages/elynx_data[bench]`.
2. Convert ELAsTiCC's training set once (about 1.85 million objects, about 8 GB of Parquet):

   ```bash
   elynx bench convert-elasticc /path/to/FULL_ELASTICC_TRAIN.tar $ELYNX_DATA_DIR/elasticc_train_parquet
   ```

   The files are read straight from the tarball; no unpacked FITS are kept. Each class becomes a folder
   `ELASTICC_TRAIN_<class>/parquet/` with HEAD and PHOT files like elynx's. PHOT rows get `SURVEY = LSST`
   and band `Y` becomes `y`, as in elynx. ELAsTiCC's SNIDs are unique only within a class (1,383 appear in
   two classes), so each `SNID` becomes `<class>:<SNID>` (for example `TDE:68445492`); the original is in
   `SNID_ELASTICC`. The result opens with `elynx_data.Catalog` like any elynx dataset.
   An interrupted run continues where it stopped.

## The run file

One file names everything that changes between runs, so moving from TRAIN_03_dev to TRAIN_04 is a
one-line change. `elynx bench show-config` prints the shipped one:

```{literalinclude} ../packages/elynx_data/src/elynx_data/benchmarks/config.yaml
:language: yaml
```

`$VARIABLES` are read from the environment; an unset one is an error.

## Classes

`class_map.yaml` (shipped with `elynx_data`) lists:

- **Shared classes:** 21 elynx classes made with the same model as 22 ELAsTiCC classes. ELAsTiCC's two
  SLSN-I classes (with and without a host) are one class in elynx.
- **Groups:** 12 broad classes (SN Ia, SN Ibc, SN II, SLSN, TDE, KN, ...), each with its elynx and
  ELAsTiCC members. elynx-only classes (other SN Ia models, the redback classes, ...) are in their group on the
  elynx side only. The "Fast" group (FBOTs, LFBOTs, GRB afterglows) has no ELAsTiCC members.
- **Open set:** the 10 ELAsTiCC classes with no elynx counterpart (AGN, variable stars, microlensing,
  ...), used only by the unknown-class test.

## Features

`elynx bench features` picks up to `subsample.per_class` objects of each class on each side (chosen at
random with `subsample.seed`; the same seed always picks the same objects) and computes their features.
On the elynx side only objects detected by LSST are used, because every ELAsTiCC object is.

The features use one survey (`survey`, LSST), fluxes in FLUXCAL and times in observer days from the first
detection (PHOTFLAG bit 4096), so different MJD ranges do not matter.

| Feature | Meaning |
|---|---|
| `npts_b`, `ndet_b` | points and detections in band `b` (`u g r i z y`) |
| `peak_b` | log10 of the highest flux in band `b` |
| `tpeak_b` | time of that point |
| `rise_b`, `decline_b` | days from half the peak to the peak, and from the peak to half the peak (linear interpolation) |
| `snr_b` | highest flux divided by its error |
| `ndet`, `duration` | detections in all bands; days from the first to the last detection |
| `tpeak` | time of the brightest point in any band |
| `g_r`, `r_i`, `i_z` | colours (magnitudes) at `tpeak`, from fluxes interpolated in each band |

Missing values (a band with no points, a peak never followed by half its flux) are NaN. The features take
about 0.3 ms per object. Each feature file also has `DATASET`, `MODEL`, `SNID`, `GROUP`, `SHARED` (the
shared elynx class, or empty) and the true redshift and peak time.

## Reports

Each test writes a folder with `report.md`, `figures/` and `results.json`. `results.json` holds every
number and the provenance: the run file, the git commit, and each dataset's name and the SHA-256 of its
`A_DATASET.json`, so results from different runs can be compared and traced to the exact data.

## Caveats

- elynx's transient classes use the same SED models as ELAsTiCC's, so these tests mostly measure
  differences in survey, cadence, noise, hosts and selection, not in the physics.
- ELAsTiCC is itself a simulation: good transfer to it is not proof of good transfer to real LSST data.
