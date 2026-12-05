# elynx_data (package)

| Module | Purpose |
|---|---|
| `catalog.py` | `Catalog`: objects of one or more datasets (HEAD tables), keyed by (DATASET, SNID); filters |
| `classmap.py` | `ClassMap`: which label each model gets (by class ID or model name); built-in maps in `maps/` |
| `splits.py` | `Split`: train/val/test by template, object, model or host galaxy, or the user's own table |
| `prepare.py` | `Prepare`: which point and object columns the model sees, window, anchor, shortening, cleaning, targets |
| `export.py` | `export`: write prepared objects to safetensors shards with a `manifest.json` |
| `reader.py` | `ExportReader`: read an export back, one object at a time |
| `checks.py` | `shortcut_check`: can the class be guessed from length, span or survey coverage? |
| `surveycard.py` | `SurveyCard`: read and check survey cards; band features; unit conversion for PSF, sky and zero point |
| `maps/` | built-in class maps (YAML) |
| `cards/` | built-in survey cards for the 7 simulated surveys (YAML + filter curves), made by `elynx survey-cards` |
