# elynx_data

Turns finished elynx datasets into training, validation and test data. It only reads datasets and never changes them.
It does not import `elynx`, so it can be installed on a training machine without the simulator.

Install (into this project's environment): `pip install -e packages/elynx_data --no-deps`

Status: phases 1 and 2 of `.claude/ML_API_PLAN.md`: catalog, class maps, splits, preparing light curves, export to
safetensors, reading exports back, shortcut check. PyTorch loaders and balancing come next (phase 3).

```python
from elynx_data import Catalog, ClassMap, Split

cat = Catalog.open(["/media/rodot/NVMe/SimulatedLightCurves/ELYNX_TRAIN_03"])   # HEAD tables only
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

| Folder | Contents |
|---|---|
| `src/elynx_data/` | the package |
| `tests/` | tests (`pytest` in this folder; `pytest -m slow` for the real datasets) |
