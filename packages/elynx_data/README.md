# elynx_data

Turns finished elynx datasets into training, validation and test data. It only reads datasets and never changes them.
It does not import `elynx`, so it can be installed on a training machine without the simulator.

Install (into this project's environment): `pip install -e packages/elynx_data --no-deps`

Status: phase 1 of `.claude/ML_API_PLAN.md` (catalog, class maps, splits). Light curves, export and PyTorch loaders come next.

```python
from elynx_data import Catalog, ClassMap, Split

cat = Catalog.open(["/media/rodot/NVMe/SimulatedLightCurves/ELYNX_TRAIN_03"])   # HEAD tables only
cat = cat.filter(surveys=["LSST"], min_detections=2, z_true=(0, 1))
labels = ClassMap.load("broad").assign(cat)          # 12 classes; -1 = left out
split = Split.make(cat, "template", fractions=(0.8, 0.1, 0.1), seed=0)
print(split.report())                                # objects per model and split, method used, warnings
split.save("my_split.parquet")
```

| Folder | Contents |
|---|---|
| `src/elynx_data/` | the package |
| `tests/` | tests (`pytest` in this folder; `pytest -m slow` for the real datasets) |
