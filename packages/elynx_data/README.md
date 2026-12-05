# elynx_data

Turns finished elynx datasets into training, validation and test data. It only reads datasets and never changes them.
It does not import `elynx`, so it can be installed on a training machine without the simulator.

Install (into this project's environment): `pip install -e packages/elynx_data --no-deps`

Datasets can be given as folder paths, or by name if `ELYNX_OUTPUT_DIR` is set to the folder that holds them
(`export ELYNX_OUTPUT_DIR=/path/to/datasets`). The slow tests (`pytest -m slow`) use the same setting.

Status: phases 1 and 2 of `.claude/ML_API_PLAN.md` are done:
- catalog, class maps and splits
- preparing light curves, export to safetensors, reading exports back, shortcut check
- survey cards: facts about each survey (filter curves, depth, image sharpness, pixel size) that a model can read

PyTorch loaders and balancing come next (phase 3).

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
