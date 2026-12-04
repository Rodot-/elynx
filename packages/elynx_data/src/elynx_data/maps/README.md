# maps

Built-in class maps for `elynx_data.ClassMap.load(name)`. Each file lists labels in order, each with patterns:
a whole number matches the class ID (`SIM_CLASSID`), text matches the model name (`*` and `?` wildcards).

| File | Labels |
|---|---|
| `broad.yaml` | 12 broad classes by class ID (default) |
| `model.yaml` | one label per model |
| `thermonuclear_vs_cc.yaml` | thermonuclear vs. core-collapse supernovae; the rest is dropped |
