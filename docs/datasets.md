# Datasets, run modes and provenance

## Output directory (required)

Every `elynx generate` call names the dataset directory explicitly:

```bash
elynx generate -c configs/runs/train_02.yaml --output-dir /data/ELYNX_TRAIN_02
```

The model-folder prefix (GENVERSION) is the directory name unless `--genversion` is given.

| Flags | Directory must | Behaviour |
|---|---|---|
| *(none)* | not exist | new dataset; error if the directory exists |
| `--overwrite` | may exist | **warning**; the model folders written by this run are deleted first (no stale files), other folders are kept, summaries are merged |
| `--append` | exist | adds classes.  Refuses model folders that already exist (add `--overwrite` to regenerate them) and runs whose `surveys`, `survey_overrides`, `trigger`, `cosmology`, `sky`, `time_shift`, `truth` or `mw_dust` differ from the dataset (`--force-append` overrides, with a note in the history) |
| `--resume` | exist | continues an interrupted run: complete classes (README present) are skipped, partial class folders are regenerated; seeds and SNIDs are identical to an uninterrupted run |

## Bookkeeping files

* **`A_DATASET.json`**: dataset name, creation date and git commit, the configuration fingerprint
  used for `--append` checks, the SNID block of each class (10,000,000 IDs per class, stable
  across runs) and one entry per run (id, date, mode, git commit, command line, class sizes).
* **`A_HISTORY.TXT`**: human-readable run log, one `START` / `CMD` / `MODEL` / `END` line per event.
* **`A_MODEL_SUMMARY.TXT/.json`**: per model, the run that wrote it (`RUN_ID`, `RUN_DATE`) and
  `APPENDED` (1 if added to the dataset by a later `--append` run).

## Provenance inside the data files

| Where | What |
|---|---|
| FITS headers (HEAD, PHOT, TRUEGRID) | `ELYNXVER`, `ELYNXGIT`, `RUN_ID`, `RUN_DATE`, `DSCREATE` (dataset creation), `APPENDED` (T/F); appended files also `APPNDATE` and `APPEND_DATE` |
| Parquet key-value metadata | the same keys (`APPEND_DATE` for appended files) |
| HEAD column | `SIM_RUN_ID` (run that produced the object) |
| Model `.README` | a `# APPENDED <date> ... to the dataset created <date>` line and an `APPEND` block (date, git commit, elynx version, command, dataset creation date) for appended models; `provenance` and the full run configuration for all models |

`elynx.io.read_provenance(path)` returns these keys for any FITS or Parquet file.

## Seeds

Each class uses an independent seed derived from (`seed`, class name), so a class's objects do
not depend on which other classes are in the run, and `--append` / `--resume` / `--overwrite`
reproduce the same objects for the same configuration.
