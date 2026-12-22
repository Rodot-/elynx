# elynx_data

Turns finished elynx datasets into training, validation and test data. It only reads datasets and never changes them.
It does not import `elynx`, so it can be installed on a training machine without the simulator.

Install (into this project's environment): `pip install -e packages/elynx_data --no-deps`

Datasets can be given as folder paths, or by name if `ELYNX_OUTPUT_DIR` is set to the folder that holds them
(`export ELYNX_OUTPUT_DIR=/path/to/datasets`). The slow tests (`pytest -m slow`) use the same setting.

Version 0.1.0, released with elynx 0.4.0. The user guide is the docs page "Training data for PyTorch"
(`docs/training_data.md`). Phases 1 to 4 of `.claude/ML_API_PLAN.md` are done:
- catalog, class maps and splits
- preparing light curves, export to safetensors, reading exports back, shortcut check
- survey cards: facts about each survey (filter curves, depth, image sharpness, pixel size) that a model can read
- PyTorch loaders, balancing, class and redshift targets, leave-one-survey-out tests
- Parquet export (`export(..., file_format="parquet")`), and loading on several GPUs
- (phase 5, not yet released) more targets: noiseless light curves, host galaxies, filling in hidden points,
  forecasting; early-time data; augmentations
- (phase 6, not yet released) views and masks for self-supervised (JEPA-style) training, more augmentations, and
  ready-made loaders by use case
- (not yet released) LSST alerts in ELAsTiCC's Avro format and DIA tables for testing alert brokers
  (`elynx_data.alerts`, command `elynx alerts`; needs `fastavro`)

All planned phases are done. Next: docstrings, type hints and code style (plan H).

(not yet released) Host-galaxy images: reference images of each object's host for any survey, drawn on the GPU
(`host_images.py`; see "Host-galaxy images" below and the docs page of the same name).

```python
from elynx_data import Catalog, ClassMap, ExportReader, Prepare, Split, export, shortcut_check

cat = Catalog.open(["ELYNX_TRAIN_03_dev"])   # HEAD tables only; a folder path, or a name inside $ELYNX_OUTPUT_DIR
cat = cat.filter(surveys=["LSST"], min_detections=2, z_true=(0, 1))
labels = ClassMap.load("broad").assign(cat)          # 12 classes; -1 = left out
split = Split.make(cat, "template", fractions=(0.8, 0.1, 0.1), seed=0)
print(split.report())                                # objects per model and split, method used, warnings
split.save("my_split.parquet")

# what the model sees: chosen point and object columns; no redshift unless asked; truth columns refused
prep = Prepare(points=["flux", "flux_err", "band", "detected"], objects=["photoz", "host_mags"],
               window=(-30, 100), anchor="first_detection", targets=["class", "redshift"])
export(cat, split, prep, "output/exports/my_export")   # manifest.json + safetensors shards
train = ExportReader("output/exports/my_export", "train")
obj = train[0]   # {"points": {...}, "features", "features_mask", "targets", "meta"}
print(shortcut_check("output/exports/my_export"))   # can the class be guessed from length or span?
```

## PyTorch loaders

```python
from elynx_data import Balance, make_loader
from elynx_data.encodings import band_table

train = make_loader("output/exports/my_export", "train", batch_size=None, max_points=65536, bucket=True,
                    balance=Balance(by=["class", "redshift"], max_repeat=10), survey_dropout=0.2)
val = make_loader("output/exports/my_export", "val", batch_size=256)
bands, present, names = band_table(train)       # one row per band, from the survey cards
for epoch in range(10):
    for batch in train:                         # a dict of tensors: time, flux, band, mask, class, redshift, ...
        x = bands[batch["band"]]                # band description of every point
        ...                                     # your model and loss
```

- **Batches** are dicts of tensors. Padded batches are [objects, longest light curve] with a `mask`; packed batches
  (`padded=False`) put all points end to end, with `offsets`. Batches are built many objects at a time, straight from
  the files.
- **Batch size:** `batch_size` objects, or as many as fit in `max_points` padded points. Use `bucket=True` to group
  light curves of similar length. Without it, most of a padded batch can be padding: in TRAIN_03, 93% with 256
  random objects, because a few light curves are very long.
- **Same seed, same batches:** with any number of workers, and on any number of GPUs (`rank`, `world_size`; read from
  `torch.distributed` when it runs). Each GPU gets an equal share.
- **Stop and resume:** `loader.state_dict()` saves the epoch and the number of batches done;
  `loader.load_state_dict(state)` continues from there.
- **Where the data lives:** memory-mapped files (default; workers share them), `in_memory=True` (read into memory), or
  `in_memory="cuda"` (batches built on the GPU; use `num_workers=0`).
- **Balancing** (training only): `Balance(by=[...])` with any mix of `class`, `model`, `redshift`, `length`, `survey`
  and `dataset`. `power` goes from 0 (the natural mix) to 1 (equal groups). `max_repeat` limits how often an object
  can be used in one epoch, and `per_class=n` uses n objects of every class. `Balance(...).report(loader.dataset.store)` shows counts
  before and after. `class_weights(loader.dataset.store)` gives loss weights instead.
- **Targets:** `class` and `redshift` (`RedshiftTarget("log1p")` for log(1 + z)). Make your own by subclassing
  `elynx_data.targets.Target`.
- **Dropout:** `survey_dropout` and `band_dropout` leave out whole surveys or bands of an object at random. At least
  one is always kept.
- **New survey tests:** `leave_out(export, survey="DECAM")` gives loaders that train without DECam. The test is run
  twice: on the surveys seen in training, and on DECam alone. The band table still describes DECam's bands.
  For many surveys at once (e.g. made-up ones): `split_surveys` and `cross_survey`.
- **Rest frame:** `encodings.rest_frame_curves(curves, grid, z)` shifts the filter curves to the object's rest frame.
  Use it only with a redshift the model is allowed to know, such as a photo-z.
- **Speed:** `elynx_data.bench.loader_speed(loader)`.

Speed on this machine (TRAIN_03 train split, 160,000 objects; batches of 256; 32-core CPU, RTX 5070 Ti):

| Setting | objects/s | padding |
|---|---|---|
| memory-mapped, no workers | 20,000 | 93% |
| memory-mapped, 4 workers | 17,000 | 93% |
| read into memory, no workers | 48,000 | 93% |
| built on the GPU | 250,000 | 93% |
| `max_points=65536, bucket=True`, 4 workers | 54,000 | 13% |
| packed (`padded=False`), 4 workers | 54,000 | 0% |
| balanced + survey dropout, 4 workers | 16,000 | 94% |

With padded random batches, most of the time goes into padding. Workers send whole padded batches between processes,
so they help only when there is little padding.

## More targets, early-time data and augmentations

```python
from elynx_data.transforms import AddNoise, Forecast, Interpolate, PointDropout, TimeShift, Truncate

prep = Prepare(points=["flux", "flux_err", "band"], targets=["class", "noiseless", "host"])
export(cat, Split.make(cat, "host"), prep, "output/exports/more_targets")
train = make_loader("output/exports/more_targets", "train",
                    transforms=[TimeShift(5), PointDropout(0.2), AddNoise(0.5), Forecast(days=(0, 30))])
batch = next(iter(train))
# batch["time"], batch["flux"]: the visible points; batch["query_time"], batch["query_flux"]: the hidden ones
# batch["true_flux"] [objects, bands, times], batch["true_band"], batch["true_time"]: the noiseless light curve
# batch["host"], batch["host_mask"]: host stellar mass and star-formation rate
```

- **Noiseless light curve** (`noiseless`): the model flux without noise, from the TRUEGRID files. It is put on a grid
  of times from the anchor: by default every day over the window, in the bands the object was observed in
  (`true_curve_bands="all"` gives every band). On real data it matches each observation's true flux. TRAIN_03 with
  this target: 5 minutes to export, 6 GB of memory, 2.5 GB of files.
- **Host galaxy** (`host`): stellar mass and star-formation rate by default (`host_targets`), with a mask for missing
  values. They cannot also be inputs. Use a `host` split, as host galaxies repeat.
- **Filling in and forecasting:** `Interpolate(fraction)` hides a random share of the points. `Forecast(days)` hides
  every point after a random time. The hidden points come back as `query_*`. These two are tasks, not
  augmentations, so `leave_out` keeps them for validation and testing too.
- **Early-time data:** `Truncate(days=(0, 30))` keeps only the points up to a random time after the first detection.
  A tiny model trained this way on TRAIN_03 reaches a balanced accuracy of 0.52 after 5 days, 0.65 after 10, 0.77
  after 20 and 0.82 after 30 (chance 0.083). On whole light curves it scores only 0.36, since it never saw them in
  training.
- **Augmentations:** `PointDropout`, `TimeShift`, `TimeCrop`, `AddNoise`, `FluxScale`, plus `survey_dropout` and
  `band_dropout`. They are seeded, so the same seed gives the same batches.
  - Each lists in `breaks` the targets it makes untrue. `FluxScale` changes the brightness, so the redshift no longer
    fits it, and a loader refuses that pair unless `allow_broken_targets=True`.
  - `TimeShift` and `FluxScale` are applied to the noiseless curve too, so it stays true.

## Views and JEPA masks (self-supervised training)

```python
from elynx_data import make_loader, recipes
from elynx_data.transforms import KeepBands, MaskBlocks
from elynx_data.views import GlobalLocalViews, View, survey_split

views = GlobalLocalViews(n_global=2, n_local=4, local_days=(5, 20), overlap="within")
views += [View([survey_split(where=lambda card: card is not None and card.info["site"] == "space")])]
loader = make_loader("output/exports/my_export", "train", views=views, keep_base=False)
batch = next(iter(loader))
for v in batch["views"]:      # one dict per view: time, flux, band, mask, ..., valid, span, bands
    ...
loaders = recipes.jepa("output/exports/my_export")   # or recipes.classify / redshift / forecast
```

- **A view** is a list of transforms applied to its own copy of each object's points. `batch["views"]` has one dict
  per view.
  - `valid` flags objects with too little data in that view (`min_points`, `min_detections`). They are kept, so the
    batch shape does not change.
  - `span` and `bands` say which part of the noiseless curve a view covers.
- **`GlobalLocalViews`:** global views cover a long stretch and most surveys. Local views cover a short stretch
  (sizes in days), or a few bands or surveys. `overlap` puts the local views anywhere, inside the first global view,
  or outside it. For sizes in points, use `View([KeepPoints((lo, hi))])`.
- **JEPA masks** (`MaskBlocks`): hide blocks of time, whole bands, or whole surveys as targets (`query_*`, with
  `query_block`).
  - The context never holds a target point, unless `overlap=True`.
  - Give the predictor only `query_time` and `query_band`; the hidden fluxes are for the target encoder.
  - `survey_split` picks the target surveys by name, by a property from the survey card, or at random.
- **More augmentations:** `Gaps`, `CropDays`, `KeepPoints`, `KeepBands` and `KeepSurveys`, which choose by name, by
  property (for example `pivot_A`, the band's central wavelength from the cards) or at random.
  - `Redshift(dz_max)` moves an object to a new redshift. It stretches the times and changes the brightness, and
    updates the redshift and noiseless targets to match.
  - `Redshift` is only approximate (`approximate = True`): the spectrum is not moved through the filters, and the
    survey's selection is not redone.
- **Seeds:** every view of every batch has its own random numbers. Batches are the same with any number of workers,
  and the same object gets different views at different places in an epoch.
- **Ready-made loaders** (`elynx_data.recipes`): `classify`, `redshift`, `forecast` and `jepa`. Each gives train, val
  and test loaders with sensible settings, which you can change.
- **Speed** on TRAIN_03, in objects per second (batches of up to 65,536 padded points):

  | Setting | objects/s |
  |---|---|
  | no views | 25,000 |
  | 8 views, 4 workers | 8,300 |
  | 8 views, on the GPU | 13,400 |
  | `recipes.jepa` (on the GPU) | 11,800 |

## Host-galaxy images

After `elynx add-host-images` (simulator), a dataset has a `HOSTIMG/` folder with one HST picture and one smooth model
per host galaxy. `host_images.py` draws them as any survey would see them (from its card) and adds them to batches:

```python
from elynx_data.host_images import HostImages, HostImageLoader
from elynx_data.splits import Split

H = HostImages("ELYNX_TRAIN_03_dev").to("cuda")
split = Split.make(catalog, method="host", host_images=H)   # no galaxy picture in two parts
loader = HostImageLoader(make_loader(...), H, surveys=["LSST", "EUCLID"])
batch["host_image"]["LSST"]                                 # (B, 6, 64, 64), nJy per pixel
```

About 8,000 objects per second for 3 surveys (13 bands) on one GPU. After `elynx add-real-host-images`, real survey
stamps of the same hosts can be added too: `HostImages.draw_real(rows, "legacysurveys")`, or
`HostImageLoader(..., real=["legacysurveys", "ztf"])` (`batch["host_image_real"]`). With bulge maps
(`elynx add-host-images`), `gradients=True` gives colour gradients (bulges redder than disks), and
`HostImages.draw_visits` / `HostImageLoader(..., visits=8)` give science, reference and difference images of
single observations. See the docs page "Host-galaxy images".

## Benchmarks

`elynx_data.benchmarks` (install with `pip install -e packages/elynx_data[bench]`) holds the shared tools
of the generalization tests (issues #79, #80): a converter for ELAsTiCC's training set, an
elynx/ELAsTiCC class map, a run file, light-curve features and a report writer. They are run with
`elynx bench ...`; see the "Benchmarks" page of the docs.

## Code style

Same rules as the simulator: `ruff format .` and `ruff check .` (settings in this package's
`pyproject.toml`), and `mypy` from the top folder. Every public function, class and method has a
numpy-style docstring and type hints; `tests/test_code_style.py` in the top folder checks this.

## Survey cards

A survey card lists facts that any survey publishes: filter response curves, depth, PSF width, pixel size, exposure
times, telescope size. The 7 simulated surveys come with cards (`src/elynx_data/cards/`). A model that reads these
facts, instead of a learned survey ID, can be tried on a survey it has never seen.

```python
from elynx_data.surveycard import SurveyCard

card = SurveyCard.load("LSST")
card.curve_summary("r")              # pivot wavelength, width, skewness, robust skewness, peak

prep = Prepare(points=["flux", "flux_err", "band", "psf_fwhm", "sky_noise", "exptime"],
               band_features=["curve", "curve_summary", "depth", "space"])
export(cat, split, prep, "output/exports/with_cards")
values, present, names = ExportReader("output/exports/with_cards", "train").band_features()
# values[k] describes band k; points["band"] holds k for every point
```

- **Band features** are stored once per band, not per point.
- **Filter shape:** `curve_summary` includes `skew`, the third moment of the curve, which a faint tail far from the
  band can dominate (LSST u: 10.8). `skew_robust` measures lopsidedness from the wavelengths that hold 10%, 50% and
  90% of the light, so it hardly notices such tails (LSST u: −0.16). Real bands lie between −0.16 and +0.23.
- **New point columns** are in the same units for every survey: `psf_fwhm` (arcsec), `sky_noise` (nJy in 1 square
  arcsec) and `njy_per_e` (nJy per electron).
- **Exposure times:** datasets made before elynx 0.3.0 have no `EXPTIME`. For them, `exptime` takes the card's typical
  value for the band, and `exptime_mask` is False to show it was not measured.
- **Atmosphere:** `card.includes_atmosphere` says whether the curves include the atmosphere: True (LSST, PS1, DECam,
  made-up ground surveys with an atmosphere), False (ZTF, older made-up ground surveys), None (space), or one value
  per band when bands differ. `card.notes` explains it in words. Cards made before elynx 0.4 have neither.
- **New surveys:** to add one, or replace a built-in card, see `src/elynx_data/cards/README.md`.
- **SELDON:** `elynx_data.seldon.SeldonDataModule` gives batches in SELDON's format from an export (a drop-in for its
  `FlexibleLightCurveDataLoader`); `scripts/to_seldon_parquet.py` writes a Parquet file SELDON reads unchanged, and
  `scripts/make_seldon_config.py` writes a SELDON training config for it. See the
  docs page "Training data for PyTorch".
- **Made-up surveys:** their cards come with the dataset (`A_CARDS/`) and are found, copied into the export and used
  without any setting. For many surveys: `Balance(survey_groups="made_up")`, `split_surveys` and `cross_survey`
  (or `recipes.cross_survey`). See the docs page "Training data for PyTorch".

| Folder | Contents |
|---|---|
| `src/elynx_data/` | the package |
| `tests/` | tests (`pytest` in this folder; `pytest -m slow` for the real datasets) |

## What the test-only model shows on TRAIN_03

A tiny model (in the tests, not the package) was trained for 6 minutes on the GPU (1 GB of GPU memory) with the
TRAIN_03 template split. It sees flux, flux error, band, time and host data. Balanced accuracy on the test split
(chance 0.083):

| What the model sees | balanced accuracy |
|---|---|
| everything | 0.92 |
| no flux (errors still there) | 0.78 |
| no flux, no host data | 0.72 |
| only times and bands | 0.36 |
| only times | 0.14 |

- **The flux errors carry the light curve.** They grow with brightness, as in real surveys, so hiding the flux alone
  hides little.
- **Times and bands alone give a lot away:** 0.36, against 0.17 for the simple shortcut check. When an object is seen,
  and in which bands, depends on its class. Some of this is physics, for example which band detects it first. The rest
  may be how the simulation chooses windows and follow-up. Keep this in mind when reading scores.
- **Leaving out one survey:** trained without DECam, the model scores 0.88 on the surveys it saw, but only 0.15 on DECam
  alone (chance 0.10 there). Without ZTF: 0.91 on the seen surveys, 0.10 on ZTF alone (chance 0.08). The tiny model
  does not carry over to a survey it has never seen; this test measures how far a real model gets.
