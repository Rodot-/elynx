(training-data)=
# Training data for PyTorch (`elynx_data`)

`elynx_data` turns finished datasets into training, validation and test data for PyTorch. It is a separate
package in `packages/elynx_data`. It only reads datasets, never changes them, and does not import `elynx`, so a
training machine does not need the simulator.

```bash
pip install -e packages/elynx_data --no-deps   # needs numpy, pandas, pyarrow, pyyaml, safetensors, torch
export ELYNX_OUTPUT_DIR=/path/to/datasets      # optional: open datasets by name
```

## The steps

```text
datasets -> Catalog -> Split -> Prepare -> export -> make_loader -> your model
```

```python
from elynx_data import Balance, Catalog, Prepare, Split, export, make_loader, shortcut_check

cat = Catalog.open(["ELYNX_TRAIN_03_dev"])                   # HEAD tables only
split = Split.make(cat, "template", seed=0)                  # 80 / 10 / 10 by default
prep = Prepare(points=["flux", "flux_err", "band"], objects=["photoz"],
               targets=["class", "redshift"], band_features=["curve", "depth"])
export(cat, split, prep, "output/exports/my_export")        # about 3 minutes for all of TRAIN_03
print(shortcut_check("output/exports/my_export"))           # can the class be guessed without the light curve?

train = make_loader("output/exports/my_export", "train", batch_size=None, max_points=65536, bucket=True,
                    balance=Balance(by=["class"], max_repeat=10))
for batch in train:
    ...   # batch["flux"], batch["mask"], batch["class"], ...: plain tensors
```

### Catalog
`Catalog.open` reads the HEAD tables of one or more datasets. Objects are identified by (dataset, SNID), because the
same SNID can appear in two datasets. `cat.filter(...)` keeps objects by model, class, redshift, survey detections
or length.

### Class maps
Which label each model gets. Built in: `broad` (the default: 12 classes in TRAIN_03), `model` (all 40), and
`thermonuclear_vs_cc`. Your own map is a short YAML file; models it does not list are dropped, or cause an error.

### Splits
`Split.make(cat, method)`, where `method` is one of:
- `template` (default): every template stays in one split, so the model is tested on templates it has not seen.
  Models with fewer than 20 templates fall back to a random split, and `split.report()` lists them.
- `random`: objects are split one by one.
- `model`: whole models are held out.
- `host`: every host galaxy stays in one split.

You can also pass your own table. The same inputs and seed always give the same split.

(named-splits)=
### Named splits stored in a dataset
A dataset can keep its splits in a `SPLITS/` folder, so everyone uses the same train, validation and test objects
([#187](https://github.com/Rodot-/elynx/issues/187)). Each split is a small file that picks rows and columns of the
dataset; nothing is copied.

- **`base.yaml` + `base.parquet`:** the top split, called `<DATASET>_TRAIN`, `<DATASET>_VAL` and `<DATASET>_TEST`
  (for the paper dataset: `ELYNX_FULL_01_TRAIN`, and so on). The Parquet table (a few MB) says which part each
  object is in. It's the result of the random draw, so the split stays the same when the code changes.
- **Child splits (`<SUFFIX>.yaml`):** rules on top of a parent: which models, which surveys (per part), which
  columns, which days around the first detection. Their parts are named `<DATASET>_TEST_<SUFFIX>` (and `_TRAIN_`,
  `_VAL_`). A child can only **narrow** its parent, so an object never moves between train, validation and test.
  Loading a child that would add models, surveys, columns or days fails.
- **`README.md`:** written each time a split is added: every split, its names, counts and rules.

```bash
elynx split make ELYNX_FULL_01                       # 80/10/10, templates kept together (the default)
elynx split child ELYNX_FULL_01 EARLY --window 30 30 --note "first month"
elynx split child ELYNX_FULL_01 SURVEY --train-surveys LSST,ZTF --test-surveys PS1
elynx split check ELYNX_FULL_01                      # parts disjoint, every object in one part, children narrow
elynx split list ELYNX_FULL_01
```

```python
from elynx_data.named_splits import load_split
fam, part = load_split("ELYNX_FULL_01_TEST_SURVEY")   # the family and the part ("test")
cat = fam.catalog(part)                                # those objects
export(fam.catalog(), fam.split, Prepare(**fam.prepare_kwargs()), "output/exports/survey")
test = make_loader("output/exports/survey", part, **fam.loader_kwargs(part))  # only PS1 points
```

- **In the run file:** `splits: {method: template, fractions: [0.8, 0.1, 0.1], seed: 1}` draws `base` when the run
  ends (the ELYNX_FULL_01 run file has it). A later run on the same dataset keeps the split, and `elynx split check`
  reports objects added since, which are in no part.
- **Timing:** drawing `base` for TRAIN_03_dev (28,554 objects) takes under a second. Every model came out at
  80/10/10.
- **Benchmarks:** `split: ELYNX_FULL_01_TEST` in the benchmark run file makes T3 and T5 train on that split's
  train part, and T3 test elynx on its test part, the same objects for every seed (the validation part is left
  out). The other tests still draw their own splits. Without `split`, T3 and T5 hold out a random 20% of each class
  per seed, as before.

### Prepare
You list everything the model sees; nothing is shown by default, not even a redshift.
- **Point columns:** `flux`, `flux_err`, `band`, `detected`, `exptime`, `psf_fwhm`, `sky_noise`, and others.
- **Object columns:** host magnitudes, photo-z, position, and others.

Columns that give away the answer (`SIM_*`, spec-z in datasets where it equals the true redshift) are refused.

The default time window is 30 days before to 100 days after the first detection. Without a window, the length of a
light curve gives away the class.

### Export
One folder with `manifest.json` and files for each split: safetensors (default) or Parquet (`file_format="parquet"`).

| | safetensors | Parquet |
|---|---|---|
| TRAIN_03 (200,000 objects) | 1.2 GB | 609 MB |
| Opening the training split | 0.01 s (memory-mapped) | 1 s (read into memory) |
| Batches per second afterwards | the same | the same |
| Workers | share the same memory | each worker started with `spawn` reads its own copy |
| Readable by | `elynx_data`, safetensors | also pandas, polars, Spark, DuckDB: one row per object, points as lists |

Scaling numbers (mean, spread, percentiles) come from the training split only, and are saved in the manifest.

## Survey cards
A card holds facts that any survey publishes: filter curves, depth, PSF width, pixel size, exposure times and
telescope size. A model that reads these, instead of a learned survey ID, can be tried on a survey it has never
seen. The 7 simulated surveys have cards (`elynx survey-cards`; see {doc}`surveys`). With `band_features=[...]`
the export stores one row per band; `elynx_data.encodings.band_table(loader)` gives it as tensors, and
`table[batch["band"]]` looks up every point's band.

## Loaders

- **Batches** are dicts of tensors. Padded batches are [objects, longest light curve] with a `mask`. Packed batches
  (`padded=False`) put all points end to end, with `offsets`.
- **Batch size:** a number of objects (`batch_size`), or as many as fit in `max_points` padded points. Add
  `bucket=True` to group light curves of similar length. With plain random batches of 256 TRAIN_03 objects, 93% of a
  batch is padding.
- **Where the data lives:** memory-mapped files (default), `in_memory=True`, or `in_memory="cuda"`: the whole export
  on the GPU, with batches built there.
- **Same seed, same batches:** with any number of workers.
- **Several GPUs:** each rank gets an equal share of the batches. Rank and world size are read from
  `torch.distributed`. Tested with 2 and 3 processes, including a model trained with `DistributedDataParallel`.
- **Stop and resume:** `loader.state_dict()` and `loader.load_state_dict()` continue part way through an epoch.
- **Balancing** (`Balance`): by class, model, redshift, length, survey and dataset, with a limit on repeats.
  `class_weights` gives weights for a loss function instead.
- **Targets:** class and redshift; make your own by subclassing `Target`.
- **Dropout:** `survey_dropout` and `band_dropout` hide whole surveys or bands of an object at random.
- **New-survey tests:** `leave_out(export, survey="DECAM")` trains without DECam. It then tests on the surveys seen
  in training and on DECam alone, separately.

Speed on one machine (TRAIN_03, 256 objects per batch, 32-core CPU, RTX 5070 Ti):

| Setting | objects per second |
|---|---|
| memory-mapped files | 20,000 |
| read into memory | 48,000 |
| on the GPU | 250,000 |
| `max_points=65536, bucket=True`, 4 workers | 54,000 |

Measure your own machine with `elynx_data.bench.loader_speed(loader)`.

## Made-up surveys

Datasets that use made-up surveys (see {doc}`madeup_surveys`) store their cards in `A_CARDS/`. `elynx_data` uses
them without any setting:

- `Catalog.cards()` lists them. Two datasets with different cards for the same survey label are refused.
- `export` copies them into the export (`cards/`), so an export always has the cards it was made with. Cards given in
  `Prepare(cards=...)` still replace them.
- Loaders read them: `loader.dataset.batch_info["cards"]`, `KeepSurveys(where=...)` and `survey_split(where=...)`
  see `card.info["made_up"]`.

With many surveys:

- **Any number of surveys:** `balance.survey_sets` gives a yes/no table (object x survey).
- **Balancing:** balancing by every set of surveys gives far too many groups. `Balance(by=["survey"],
  survey_groups="made_up")` balances by the groups `real` and `made_up` instead. `survey_groups` can also be a dict
  ({label: group}) or a function of the label and its card.
- **Survey splits:** `split_surveys(export, (0.6, 0.2, 0.2), seed=0, where=...)` splits survey labels into training,
  validation and test surveys. The same seed gives the same split, and `where` picks which surveys are split.
- **Tests on unseen surveys:** `cross_survey(export, train_surveys, test_surveys, val_surveys=...)` gives `train`,
  `val`, `test_seen` and `test_unseen` loaders, like `leave_out` but for many surveys. The ready-made
  `recipes.cross_survey(export)` splits the made-up surveys, trains on some, and tests on unseen made-up surveys and
  on the real surveys (`test_real`).
- **Card coverage:** `checks.card_coverage(export, train_surveys, test_surveys)` compares every band feature of
  the test surveys with the range of the training surveys. It gives one row per feature and survey, with the number
  of bands outside the range and how far outside they are (in units of the training range). `cross_survey` warns
  when a test or validation survey has bands outside it. For example, made-up set A has only symmetric filters, so
  all 7 real surveys' `skew` values, and JWST's wavelengths, are outside its range.

```python
from elynx_data import recipes

loaders = recipes.cross_survey("output/exports/with_madeup", seed=0)
loaders["surveys"]          # {"train": [...], "val": [...], "test": [...], "other": ["LSST", "ZTF", ...]}
for batch in loaders["train"]:
    ...                     # train on the training surveys; read the band table to know each band
```

## More targets, early-time data and augmentations

Not yet released (see the changelog).

- **Targets:**
  - `noiseless`: the noiseless light curve from the TRUEGRID files, put on a grid of times from the anchor. It
    matches each observation's true flux in TRAIN_01-03.
  - `host`: host stellar mass and star-formation rate.
  - Filling in hidden points (`Interpolate`) and forecasting (`Forecast`). The hidden points are returned as
    `query_time`, `query_band`, `query_flux`, ... and are left out of the inputs.
- **Early-time data:** `Truncate(days=(0, 30))` cuts each light curve at a random time after the first detection.
  A tiny model trained this way on TRAIN_03 reaches a balanced accuracy of 0.52 after 5 days and 0.82 after 30
  (chance 0.083).
- **Augmentations:** dropping points, shifting time, cropping, adding noise, and scaling brightness, from
  `elynx_data.transforms`. Each one says which targets it makes untrue: scaling the brightness no longer fits the
  redshift, so that pair is refused unless allowed.

```python
from elynx_data.transforms import Forecast, PointDropout, TimeShift

prep = Prepare(points=["flux", "flux_err", "band"], targets=["class", "noiseless", "host"])
train = make_loader(export_dir, "train", transforms=[TimeShift(5), PointDropout(0.2), Forecast(days=(0, 30))])
```

## Views for self-supervised training

Not yet released (see the changelog).

- **Several views per object** (`elynx_data.views`): each view is a list of transforms on its own copy of the
  points. `batch["views"]` holds one dict per view, with `valid` marking objects that have too little data in it.
- **`GlobalLocalViews`:** long views with most surveys, and short views with a few bands or surveys.
- **JEPA masks** (`MaskBlocks`): hide blocks of time, whole bands or whole surveys as targets. No target point is
  left in the context.
- **Survey splits** (`survey_split`): context from some surveys, targets from others, chosen by name, by a property
  from the survey card (for example space telescopes only), or at random.
- **More augmentations:** gaps, crops, keeping only some bands or surveys, and an approximate change of redshift.
- **Ready-made loaders** by use case: `recipes.classify`, `redshift`, `forecast` and `jepa`.

With 8 views per object, TRAIN_03 loads at about 13,000 objects per second on the GPU of the test machine.

## Using the data with SELDON

[SELDON](https://github.com/skai-institute/seldon) is a light-curve model with its own data loader
(`FlexibleLightCurveDataLoader`). There are two ways to give it our data, and a script that writes a whole training
config for the first. All were checked with SELDON's own code at commit `575c4d6` (`seldon_core` 1.3.0).

**1. A Parquet file that SELDON reads unchanged.** `scripts/to_seldon_parquet.py` turns dataset folders into one file
with a row per object and the points as lists, in the columns SELDON reads (`MJD`, `FLUXCAL`, `FLUXCALERR`, `BAND`,
`PHOTFLAG`, `ELASTICC_class`, `REDSHIFT_FINAL`, ...):

```bash
python scripts/to_seldon_parquet.py ELYNX_TRAIN_03_dev -o train_03_dev_lsst.parquet  # LSST, SELDON's band map
python scripts/to_seldon_parquet.py ELYNX_TRAIN_03_dev -o train_03_dev_all.parquet --surveys all --band-names survey
```

- **Bands:** SELDON numbers bands with a band map. Several surveys share letters (LSST `g` and ZTF `g`), and Euclid
  and made-up bands are in none of SELDON's maps, so use `--band-names survey`: it names bands `SURVEY_band` and writes
  a band map (`<output>.bands.json`). SELDON's latest loader looks every band name up in lower case, so the map holds
  both `LSST_g` and `lsst_g`. Plain names (the default) are for LSST alone.
- **Classes:** `ELASTICC_class` is the model name (`SNIa-SALT3`, ...). SELDON's `column_map` only renames file columns;
  the grouping into classes is its `class_mapping` (model name to class name), set in the training config. Names
  missing from it stay classes of their own. `make_seldon_config.py` (below) fills it in for all 40 models.
- **Redshift:** SELDON drops objects with a missing `REDSHIFT_FINAL` or `REDSHIFT_FINAL_ERR`. Our datasets have both
  for every object.
- **Size:** all of TRAIN_03, LSST only: 200,002 objects, 28.7 million points, 0.8 GB, 85 s and 1.8 GB of memory to
  write. SELDON reads it in about 30 s (5.5 GB) and keeps the 117,923 objects with at least 5 LSST detections (its
  `min_points`).
- The file is written one chunk at a time, so memory stays low.

**A training config.** `scripts/make_seldon_config.py` starts from one of SELDON's own configs (by default
`TAE/configs/ModularSELDON.yaml`) and fills in everything that depends on our data:

```bash
python scripts/to_seldon_parquet.py ELYNX_TRAIN_03_dev -o dev.parquet \
    --surveys LSST,ZTF,PS1,DECAM,ROMAN,JWST,EUCLID --band-names survey
python scripts/make_seldon_config.py --seldon ~/seldon --data dev.parquet --preset jepa --out runs/jepa \
    --cards-from $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev
cd ~/seldon && OMP_NUM_THREADS=2 python train.py --config-path $PWD/runs/jepa --config-name config
```

- **Classes:** our 40 models are added to SELDON's `class_mapping`, onto SELDON's class names (`SNIa`, `SNII`,
  `SNIIb`, `SNIIn`, `SNIb/c`, `SNIax`, `SLSN`, `PISN`, `KN`, `TDE`, `ILOT`, `CART`), plus `GRB` (GRB afterglows) and
  `FBOT` (the two FBOT models). `class_filter` and the model's `num_classes` follow the classes in the data (14 for
  TRAIN_03). `--classes model` keeps one class per model.
- **Bands:** each survey and band gets its own number and its own filter curve from our survey cards, written to
  `<out>/bands/`. Both the loader and the model's band embedding use them (SELDON's `BandIndexMap(mode="files")`), so
  made-up surveys work too (`--cards-from` points to the dataset folders that hold their cards).
- **Presets:** `jepa` has 4 views, JEPA weight 1 and every other loss weight 0, batch size 32. `autoencoder` has 1
  view; reconstruction 1, ELBO 0.005, energy 0.005 and redshift 1 (the values in SELDON's own comments); I2SB and JEPA
  0; `preprocess_reconstruction_loss` on (the reconstruction loss is taken on the approximate log of the flux); batch
  size 16.
- **Training:** `--max-steps` (default 2,000), `--lr` (3e-4), `--warmup-steps` (a tenth of the steps),
  `--num-workers` (2) and `--batch-size`. Everything else is SELDON's; any value can still be changed on `train.py`'s
  command line (for example `trainer_params.max_steps=50`).
- **Test runs** (2,000 steps each with SELDON's own `train.py` and loader, TRAIN_03_dev with the 7 real surveys:
  28,524 objects kept, 35 bands; babybunny, one RTX 2080):

  | Preset | Batch size | GPU memory | Time | Loss, first 10% → last 10% of steps |
  |---|---|---|---|---|
  | `jepa` | 32 | 3.7 GB | 14 min | JEPA loss 0.64 → 0.20 (validation 0.29 → 0.23) |
  | `autoencoder` | 16 | 3.3 GB | 8 min | total 769 → 181: reconstruction 630 → 161, redshift 135 → 16 |

  The autoencoder needs 5.3 GB at batch size 32. Its reconstruction loss is taken on the approximate log of the flux
  (`preprocess_reconstruction_loss`); without it the reconstruction loss ended near 2,100 and made up almost all of
  the total. Both runs had `torch.compile` switched off (`TORCH_COMPILE_DISABLE=1`):
  SELDON's `train.py` compiles the model, which failed in Triton on that machine.

**2. A drop-in data module.** `elynx_data.seldon.SeldonDataModule` has the methods of `FlexibleLightCurveDataLoader`
(`setup`, `train_dataloader`, `val_dataloader`, `test_dataloader`), the attributes SELDON's training code reads
(`class_map`, `band_index_map`, `dataset.inverse_transform`, ...), and batches with the same keys, shapes and dtypes,
so they can be fed straight into SELDON. The light curves come from an export and our loaders, so our splits,
balancing and augmentations apply:

```python
from elynx_data.seldon import SeldonDataModule
from elynx_data.transforms import Interpolate, PointDropout

data = SeldonDataModule("output/exports/TRAIN_03_cards", batch_size=32, max_points=100, max_length=400,
                        surveys=["LSST"], include_meta_data=True,
                        transforms=[PointDropout(0.2), Interpolate(0.3)])
data.setup()
for batch in data.train_dataloader():
    ...   # batch["x_input"], batch["x_input_full"], batch["in_sample_mask"], batch["class_name"], ...
```

- **What the model sees:** SELDON's "part" (`x_input`) is the points our transforms leave visible; points hidden by
  `Interpolate` or `Forecast` are only in the full light curve (`x_input_full`, marked by `in_sample_mask`).
  Without a hiding transform the part is the first `max_points` points, as SELDON's default does.
- **Scaling:** by default the flux is scaled as SELDON does (log, then divided by the log of the largest training
  flux); `log_flux=False, flux_normalization=None` keeps FLUXCAL. Time is days since the first visible point divided by
  `t_max`.
- **Not reimplemented:** SELDON's own augmentations; use ours instead. `min_points` counts points, not detections.
- **Batch format:** SELDON's at commit `575c4d6`, including `redshift_error` (with `include_meta_data=True`; the host
  photo-z error, or the spec-z error where the spec-z is used). A test compares the keys, shapes and dtypes with a
  batch from SELDON's own loader when SELDON is installed.
- **Views** (`num_views`, as in SELDON's config): with more than 1, each batch also has a global view of the whole
  light curve (keys ending in `_g0`) and `num_views` local views (`_v0`, `_v1`, ...), all starting at the main view's
  first visible point with the same time zero, as SELDON does. Each local view keeps a random part of the points (up to
  a random time, a random set of bands, a random fraction of the points, or all but a random stretch of time). These
  stand in for SELDON's own augmentations, which aren't reimplemented.
- **Speed:** about 7,500 objects per second from disk and 12,500 with `in_memory=True` (TRAIN_03, LSST, 256 per
  batch, one CPU process).
- **Needs:** an export with the `time`, `flux`, `flux_err` and `band` point columns; `include_meta_data=True` also needs
  `detected` and, for the redshift, the host photo-z (`objects=["photoz"]`). Lightning is optional: with it the module
  is a `LightningDataModule`.

## Things to know

- **Times and bands give away much of the class.** A small test model that sees only when each point was taken and
  in which band gets a balanced accuracy of 0.36 on TRAIN_03's 12 broad classes (chance 0.083). The flux errors also
  carry the light curve, since they grow with brightness. See {doc}`limitations`.
- **Unseen surveys are hard.** The same small model, trained without DECam, scores 0.15 on DECam alone (chance 0.10).
- **Very small classes** cannot be fixed by balancing: repeating an object adds no new information.
- The package README (`packages/elynx_data/README.md`) has more examples; every function is in the {doc}`api`.
