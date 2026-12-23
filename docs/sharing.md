# Sharing datasets and large-scale use

Six commands help when a dataset leaves the machine it was made on. None of them changes
the dataset folder unless it says so.

| Command | What it does | Changes the dataset? |
|---|---|---|
| `elynx checksums` | a checksum for every file, to check copies | adds 2 files at the top |
| `elynx export-hats` | HATS catalogs for LSDB, for very large runs | no |
| `elynx package-zenodo` | the files for a Zenodo record, uploaded by hand | no |
| `elynx export-dozynki` | some objects as a database for the dozynki vetting tool | no |
| `elynx alerts` | LSST alerts and DIA tables in ELAsTiCC's format, for testing alert brokers | no |
| `elynx export-selection` | several of these (and SELDON) in one resumable run, optionally of listed objects only | no |

The dashboard's *Export data…* button starts `elynx export-selection` for the whole dataset or the objects selected
in the explorer (see {doc}`dashboard`).

## Checking copies: `elynx checksums`

```bash
elynx checksums $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev        # write the lists
elynx checksums /copy/of/ELYNX_TRAIN_03_dev --verify         # check a copy
```

The first command writes two files at the top of the dataset folder:

- `SHA256SUMS`: one line per file, which the standard `sha256sum -c SHA256SUMS` can check
  without elynx;
- `A_FILES.json`: every file with its size, SHA-256 checksum, class and kind (`HEAD`,
  `PHOT`, `TRUEGRID`, `images`, `cards`, `summary` or `other`).

`--verify` reads `A_FILES.json` and reports missing files, files with the wrong size or
checksum, and files that aren't in the list; it exits with an error if it finds any.
Hidden folders (such as unfinished `add-survey` pieces) and backups are left out. Run it
again after adding surveys or images, since those change the files.

`--jobs N` sets how many files are read at once (default 2). A dataset of 100 GB takes
roughly as long as reading it from disk once.

## Large-scale use: `elynx export-hats`

[HATS](https://hats.readthedocs.io) splits a catalog into files by sky position, so
[LSDB](https://docs.lsdb.io) can query, filter and cross-match catalogs much larger than
memory, on a laptop or a cluster. This is the layout LightCurveLynx's own
`write_results_as_hats` uses. The export writes two catalogs:

- `objects`: one row per object (the HEAD tables) plus a `CLASS` column;
- `sources`: one row per observation (the PHOT tables), with the object's `RA`, `DEC` and
  `CLASS` added.

```bash
conda install -c conda-forge lsdb hats-import      # optional packages, or: pip install -e ".[hats]"
elynx export-hats $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev output/hats/TRAIN_03_dev --jobs 2 --memory-per-job 3GB
elynx export-hats DATASET OUT --class SNIa-SALT3 --survey LSST --survey ZTF   # a part only
```

Reading it back, with each object's light curve nested inside its row:

```python
import lsdb
objects = lsdb.open_catalog("output/hats/TRAIN_03_dev/objects")
sources = lsdb.open_catalog("output/hats/TRAIN_03_dev/sources")
lc = objects.join_nested(sources, left_on="SNID", right_on="SNID", nested_column_name="lc")
sn = lc.query("CLASS == 'SNIa-SALT3'").cone_search(ra=150.1, dec=2.2, radius_arcsec=3600).compute()
```

Things to know:

- `SNID` is unique across a whole dataset, which is what links the two catalogs.
- Classes have different simulation-parameter columns (`SIM_...`). The `objects` catalog has
  all of them; each object has empty values in the columns of other classes.
- The noiseless daily curves (TRUEGRID), host images and survey cards are not exported; use
  the Parquet files or `elynx_data` for those.
- The export first copies the tables into one shared layout in `OUT/_staging`, so it needs
  free disk space of about the size of the Parquet files; the folder is removed at the end.
- `--no-pictures` skips HATS's sky-coverage pictures and summary pages, which can't be drawn
  for very small catalogs.

## Publishing: `elynx package-zenodo`

```bash
elynx package-zenodo $ELYNX_OUTPUT_DIR/ELYNX_FULL_01 output/zenodo/ELYNX_FULL_01 --dry-run   # sizes only
elynx package-zenodo $ELYNX_OUTPUT_DIR/ELYNX_FULL_01 output/zenodo/ELYNX_FULL_01 --version 1.0
```

This builds the files for one [Zenodo](https://zenodo.org) record; nothing is uploaded. The
output folder gets:

- one uncompressed `.tar` archive per class folder and per extra folder (`HOSTIMG`,
  `A_CARDS`, `A_SURVEYS`). Class archives hold the Parquet files only, unless `--fits` is
  given (about twice the size). Parquet files are already compressed, so the archives aren't;
- the small top-level files (`A_HISTORY.TXT`, `A_FORMAT.TXT`, model summaries, class map),
  as they are, so they can be read on the Zenodo page;
- `README.md`: classes and counts, surveys, the elynx version and commit, how to read the
  files and how to cite;
- `.zenodo.json`: the record's metadata, with license CC-BY-4.0. **Fill in the authors
  before uploading**; they are left as `FILL IN`;
- `A_FILES.json`: every packed dataset file with its size and checksum, so
  `elynx checksums FOLDER --verify` can check the unpacked copy;
- `SHA256SUMS` for the files in the record itself.

Then create a new upload on Zenodo, add the files, and copy the fields from `.zenodo.json`
(or use it with a Zenodo upload tool).

Zenodo normally allows **50 GB and 100 files per record**. The command warns when a package is
larger. A 200,000-object dataset with made-up surveys (TRAIN_03 with sets A and B was one) is well over 50 GB even as
Parquet only, so ask Zenodo for more space for such a record first (their support form; larger records for research
data are usually granted). Datasets aren't split across records.

## Looking at objects like real ones: `elynx export-dozynki`

[dozynki](https://github.com/jkarcheski/dozynki) is a web tool for vetting and labelling transients from the LSST and
ZTF alert brokers. `elynx export-dozynki` writes some simulated objects into a database dozynki can open, so you can
look at them the way you would look at real alerts:

```bash
elynx export-dozynki $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev ~/dozynki_sim --n 5 --seed 0
DOZYNKI_DATA_DIR=~/dozynki_sim python -m dozynki      # in a dozynki checkout
```

- **Which objects:** `--n` objects of each class (or of each `--class`), chosen with `--seed` among those with at
  least one LSST detection.
- **Light curve:** LSST detections (S/N of 5 or more) as LSST alerts, and ZTF detections and non-detections. LSST
  points below S/N 5 are left out, because the real LSST stream only sends alerts for detections. Other surveys are
  left out: dozynki only knows LSST and ZTF.
- **Cutouts:** for each LSST detection, a *template* (the simulated LSST host image with sky noise), a *science*
  image (the template plus the transient, with its measured flux, as a point source) and their *difference*.
  `--no-cutouts` leaves them out.
- **Classifier panels show the true class**, as ALeRCE- and Fink-style scores of 1.0: the broad class (SN-like, Fast
  or Long) and the elynx class name. They are hidden until a blind label is given, as in dozynki.
- **Host:** the true host galaxy is the only host candidate, with its magnitudes, distance in DLR units and photo-z
  or spec-z. Other catalogs (Gaia, SIMBAD, NED, ...) are empty.
- **No broker is asked** when an object opens: every entry dozynki would fetch is already in the file. Some things
  are fetched only on a click and still go to the real services, at the simulated position: the sky view
  (Aladin), the "refresh" button, TNS, and YSE PZ or Lasair with a login. They show the real sky there, which has
  nothing to do with the simulated object.
- Written for dozynki's `master` of November 2026 (commit `f36c449`); a later dozynki may need an update here.
- Size and time: 40 objects (one per class of TRAIN_03_dev) took 28 seconds, 1 GB of memory and 9.4 MB, so about
  0.25 MB per object, most of it cutouts.

## Testing alert brokers: `elynx alerts`

`elynx alerts` turns a dataset's LSST points into the alerts an LSST alert broker receives, in the format of the
{ref}`ELAsTiCC <ref-elasticc>` challenge (Avro, schema `elasticc.v0_9_1`), plus the matching tables. It needs the
optional package `fastavro`.

```bash
elynx alerts $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev --out output/alerts/TRAIN_03_dev
elynx alerts $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev --out output/alerts/TDE --class TDE --flux-unit nJy
```

What it writes in `--out`:

| Path | What it holds |
|---|---|
| `alerts/<night>.avro` | one alert per LSST detection, in time order, one file per night |
| `DiaObject/` | one row per object with at least one LSST detection: position, Milky Way dust, redshift, host galaxy |
| `DiaSource/` | every LSST detection |
| `DiaForcedSource/` | every LSST observation of those objects, detected or not (forced photometry) |
| `Truth/` | true class (ELAsTiCC class ID and elynx class), redshift and peak time, kept apart as in ELAsTiCC |
| `manifest.json` | settings and counts |

- **An alert** holds the new detection, the object's earlier detections and forced photometry from the last
  `--history-days` (default 365, LSST's planned 12 months), and the object record. The schema is the same as
  ELAsTiCC's (checked field by field; ELAsTiCC's own schema files read the alerts).
- **Detections** are LSST points with the detection bit in `PHOTFLAG` (S/N of 5 or more, or drawn from the
  detection efficiency). Other surveys are left out for now.
- **Night:** `floor(MJD - 0.5)`, so a whole Chilean night is in one file. A night's alerts come from every class.
- **IDs:** `diaObjectId` is the SNID. A point's `diaSourceId` (and `diaForcedSourceId`) is SNID × 100,000 plus its
  number among the object's LSST points in time order; `alertId` is the detection's `diaSourceId`.
- **Flux:** FLUXCAL (zero point 27.5, as in the dataset) by default; `--flux-unit nJy` gives nanojanskys (1 FLUXCAL
  = 36.3 nJy).
- **Missing values** (no spec-z, no host magnitude) are nulls. Fields elynx doesn't simulate are null too: host
  shape and size, photo-z quantiles and a second host.
- **Positions:** a detection has the object's position, without astrometric scatter.
- `--tables-only` skips the alerts; `--overwrite` replaces earlier output (only the folders listed above).
- Size and time, TRAIN_03_dev (28,554 objects): 325,478 alerts in 2,586 nights, carrying 65 million earlier
  detections and 150 million earlier forced points in all. 3.4 GB of alerts (largest night 89 MB) and 126 MB of
  tables; 1 hour on 2 CPU cores, with a 4.1 GB memory peak. Objects in deep-drilling fields, with thousands of LSST
  points, make most of it: use `--history-days` for shorter histories. One class (SNIa-SALT3, 10,179 alerts) takes
  11 seconds and 30 MB.

