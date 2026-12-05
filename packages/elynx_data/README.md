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

Next (phase 5): more targets (interpolation, forecasting, noiseless curves, hosts) and augmentation.

```python
from elynx_data import Catalog, ClassMap, ExportReader, Prepare, Split, export, shortcut_check

cat = Catalog.open(["ELYNX_TRAIN_03"])   # HEAD tables only; a folder path, or a name inside $ELYNX_OUTPUT_DIR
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

## Survey cards

A survey card lists facts that any survey publishes: filter response curves, depth, PSF width, pixel size, exposure
times, telescope size. The 7 simulated surveys come with cards (`src/elynx_data/cards/`). A model that reads these
facts, instead of a learned survey ID, can be tried on a survey it has never seen.

```python
from elynx_data.surveycard import SurveyCard

card = SurveyCard.load("LSST")
card.curve_summary("r")              # pivot wavelength, width, skewness, peak throughput

prep = Prepare(points=["flux", "flux_err", "band", "psf_fwhm", "sky_noise", "exptime"],
               band_features=["curve", "curve_summary", "depth", "space"])
export(cat, split, prep, "output/exports/with_cards")
values, present, names = ExportReader("output/exports/with_cards", "train").band_features()
# values[k] describes band k; points["band"] holds k for every point
```

- **Band features** are stored once per band, not per point.
- **New point columns** are in the same units for every survey: `psf_fwhm` (arcsec), `sky_noise` (nJy in 1 square
  arcsec) and `njy_per_e` (nJy per electron).
- **Exposure times:** datasets made before elynx 0.3.0 have no `EXPTIME`. For them, `exptime` takes the card's typical
  value for the band, and `exptime_mask` is False to show it was not measured.
- **New surveys:** to add one, or replace a built-in card, see `src/elynx_data/cards/README.md`.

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
