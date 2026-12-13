# Datasets, run modes and provenance

## Finished datasets

| | ELYNX_TRAIN_01 | ELYNX_TRAIN_02 | ELYNX_TRAIN_03 |
|---|---|---|---|
| Classes | 21 (ELAsTiCC2) | 32 | 40 (adds 8 redback classes) |
| Objects | 210,000 | 199,992 | 200,002 |
| Observations | 120 million | 129 million | 127 million, plus 831 million from made-up surveys (466 M set A, 365 M set B) |
| Surveys | Rubin, ZTF, PS1, Roman | + Euclid, JWST; DECam added later | + Euclid, DECam, JWST; 80 made-up surveys (sets A and B) added later |
| Redshifts, class sizes | uniform, 10,000 each | rate-based | rate-based |
| Size on disk | 36 GB | 56 GB | 178 GB with host images (55 GB before set A) |
| Run file | `final_10k.yaml` | `train_02.yaml` | `train_03.yaml` |
| Status | frozen, 489 NaN rows removed | finished, 300 NaN rows removed | finished, 270 NaN rows removed |

**Size per object**, for planning bigger runs: the real surveys alone take about 0.3 MB per object (270–295 kB,
see {doc}`roadmap`). With 80 made-up surveys and host images, as in TRAIN_03, it is about 0.9 MB per object with
FITS and Parquet, or 0.5 MB with Parquet only, so 1 million objects need about 900 GB (500 GB in Parquet only).
Size grows about linearly with the number of objects ([#28](https://github.com/Rodot-/elynx/issues/28)).

**Set A in TRAIN_03.** The 40 made-up surveys in `configs/surveys/madeup/A` were added to TRAIN_03 with
`elynx add-survey` (December 2026). They observe the same 200,002 objects; 199,852 of them got at least one made-up
observation. No existing value changed, and they add no noiseless (TRUEGRID) rows. All 40 classes passed the check
that rebuilds stored noiseless curves exactly. Classes from SNIa-BayeSN onward (in alphabetical order) were made
after the BayeSN wavelength fix (see the CHANGELOG and {doc}`classes`); the fix changes no class made before it.

**Set B in TRAIN_03.** The 40 made-up surveys in `configs/surveys/madeup/B` (recipe `set_b`, seed 2; issue #26)
were added to TRAIN_03 with `elynx add-survey` in December 2026: 365 million new rows, about 48 GB, so TRAIN_03 is
now about 178 GB. Existing values are unchanged, and the noiseless curves rebuilt from the stored settings match
exactly in every class.

**Host images in TRAIN_03.** `elynx add-host-images` added a picture of every host galaxy (December 2026;
`HOSTIMG/`, 3.9 GB, 4 minutes): 62,593 hosts, 27% of them with their own HST image and the rest with an HST
look-alike. No existing value changed. `elynx add-real-host-images` then added real stamps of every host from Legacy
Surveys DR10, Pan-STARRS1, SDSS DR17 and ZTF (8.3 GB). See {doc}`host_images`.

**ELYNX_TRAIN_03_dev** (December 2026) is a smaller copy of TRAIN_03 for development and tests, made with
`elynx subset ... --per-class 1000 --seed 0` (see {doc}`cli`): up to 1,000 objects of each class, **28,554 objects** in
all (17 of the 40 classes have fewer than 1,000 in TRAIN_03 and are kept whole), with all their rows (real surveys,
made-up sets A and B, noiseless curves) and their host images (17,533 hosts). Values are the same as in TRAIN_03.
Parquet only, 17 GB. Checks: the rows of 25 random objects per class equal TRAIN_03's; drawn and real host images
are identical; `elynx_data` opens, exports and loads it.

**ATLAS and SkyMapper in TRAIN_03_dev** (December 2026, `elynx add-survey -s atlas -s skymapper`, issue #36):
28,336 of the 28,554 objects got observations, 17.8 million rows in all (ATLAS keeps every exposure). In every
class the rebuilt noiseless curves of the check objects matched the stored ones exactly, and no existing value
changed. The dataset is now 18 GB. One worker needs up to about 9.4 GB for a 1,000-object chunk (the made-up
surveys make the chunks large), so use machines with at least 10 GB per worker. TRAIN_03 itself stays as it was.

**BlackGEM in TRAIN_03_dev** (December 2026, `elynx add-survey -s blackgem`, issue #36; default schedule):
25,908 of the 28,554 objects got observations, 1.15 million rows in all; 11 minutes with 3 workers, at most 8.4 GB
for one worker. In every class the rebuilt noiseless curves of the check objects matched the stored ones exactly,
and no existing value changed. The dataset stays at about 18 GB.

The datasets are not part of the repository. These pages assume they are in the folder named by `ELYNX_OUTPUT_DIR`
(see {doc}`installation`). See {doc}`known_bugs` before using them.

`scripts/drop_nan_rows.py DATASET REMOVED.csv [--apply BACKUP_DIR]` removes rows with NaN flux from a dataset made
before the fix: it checks the new files before swapping them in, updates `NOBS`, `PTROBS_*` and DUMP, and
records the change in `A_HISTORY.TXT` and the model READMEs.  Without `--apply` it changes nothing.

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
| `--append` | exist | adds classes.  Refuses model folders that already exist (add `--overwrite` to regenerate them) and runs whose `surveys`, `survey_overrides`, `trigger`, `cosmology`, `sky`, `time_shift`, `truth`, `mw_dust` or `negative_flux` differ from the dataset (`--force-append` overrides, with a note in the history) |
| `--resume` | exist | continues an interrupted run: complete classes (README present) are skipped, partial class folders are regenerated; seeds and SNIDs are identical to an uninterrupted run |

## Adding surveys to an existing dataset

```bash
elynx add-survey -d /data/ELYNX_TRAIN_02 -s decam -c configs/runs/train_02.yaml --jobs 16
```

observes the **same objects** with a survey that was not part of the original run.  Every
quantity that defines an object's model state is in its HEAD row (`RA`, `DEC`,
`SIM_REDSHIFT_CMB`, `SIM_T0`, `SIM_MWEBV`, `SIM_<param>`), so the noiseless light curve is rebuilt
exactly:

1. **Checks**: the configuration must match the dataset fingerprint (`-c` defaults to the
   configuration stored in `A_DATASET.json` by newer datasets); class configs must match the
   stored hashes; and for `--verify N` objects per class (default 3) the stored TRUEGRID fluxes of
   an existing survey are recomputed and must agree to 1e-3 (in practice they agree exactly).
   `--force` overrides all three.
2. **Simulation**: the new survey is observed as `simulate_batch` would (time shift / field group,
   rest-frame window, band coverage, noise, detections; `followup` surveys use `MJD_TRIGGER`;
   `truth` surveys only add TRUEGRID rows), with random numbers from
   `SeedSequence([seed, crc32(class), crc32("addsurvey:" + LABEL), SNID])`: reproducible and
   independent of chunking and job count.
3. **Files**: HEAD gets `NOBS_/NDET_/TRIGGER_/SIM_TSHIFT_/SIM_FIELDGROUP_<LABEL>` (or
   `FOLLOWUP_<LABEL>`) and an updated `NOBS`; PHOT rows are merged in time order (pointers rebuilt);
   TRUEGRID rows use the object's existing grid.  **All existing values are unchanged.**  DUMP
   files are regenerated.

Limits: the selection is unchanged (an added survey never triggers; objects only the new
survey would detect are not added), and the added observations are statistically, not
bit-for-bit, equivalent to a run that included the survey from the start (different random
streams).  Re-running the same command continues an interrupted run (chunks are processed
idempotently); a survey that is already present is refused unless `--overwrite-survey` (only for
surveys added by `add-survey`; original surveys cannot be replaced).  Later `--append` runs must
include the added survey in their `surveys` list.

Made-up surveys (see {doc}`madeup_surveys`) are added the same way, by name or file path
(`-s madeup/A/MUA001`). Their survey file and card are stored in the dataset (`A_SURVEYS/`, `A_CARDS/`), and they add
no TRUEGRID rows unless their file sets `truegrid: true`.

## Bookkeeping files

* **`A_DATASET.json`**: dataset name, creation date and git commit, the configuration fingerprint
  used for `--append` checks, the SNID block of each class (10,000,000 IDs per class, stable
  across runs) and one entry per run (id, date, mode, git commit, command line, class sizes).
  Newer datasets also store the resolved run configuration (`config`) and a hash of every class
  config (`class_hashes`); `added_surveys` lists surveys added by `add-survey` (label, run, date,
  overrides); `host_images` lists `add-host-images` runs (version, date, counts, seed); `real_host_images` lists
  `add-real-host-images` runs (version, date, survey, hosts).
* **`A_HISTORY.TXT`**: human-readable run log, one `START` / `CMD` / `MODEL` / `END` line per event.
* **`A_MODEL_SUMMARY.TXT/.json`**: per model, the run that wrote it (`RUN_ID`, `RUN_DATE`) and
  `APPENDED` (1 if added to the dataset by a later `--append` run).

## Provenance inside the data files

| Where | What |
|---|---|
| FITS headers (HEAD, PHOT, TRUEGRID) | `ELYNXVER`, `ELYNXGIT`, `RUN_ID`, `RUN_DATE`, `DSCREATE` (dataset creation), `APPENDED` (T/F); appended files also `APPNDATE` and `APPEND_DATE` |
| Parquet key-value metadata | the same keys (`APPEND_DATE` for appended files) |
| FITS headers / Parquet metadata of chunks changed by `add-survey` | `ADDSURV` / `ADDED_SURVEYS` (`LABEL@run_id`, comma separated) and `ADDSDATE` / `ADDED_SURVEYS_DATE`; the original `RUN_ID` etc. are kept |
| HEAD column | `SIM_RUN_ID` (run that produced the object) |
| Model `.README` | a `# APPENDED <date> ... to the dataset created <date>` line and an `APPEND` block (date, git commit, elynx version, command, dataset creation date) for appended models; `provenance` and the full run configuration for all models; a `# ADDED SURVEY ...` line and an `added_surveys` list for surveys added later |

`elynx.io.read_provenance(path)` returns these keys for any FITS or Parquet file.

## Seeds

Each class uses an independent seed derived from (`seed`, class name), so a class's objects do
not depend on which other classes are in the run, and `--append` / `--resume` / `--overwrite`
reproduce the same objects for the same configuration.
