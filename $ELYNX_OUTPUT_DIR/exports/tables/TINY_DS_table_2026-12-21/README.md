# Table exported from the elynx dashboard

- **Dataset:** `/tmp/pytest-of-rodot/pytest-157/ds0/TINY_DS`
- **Rows:** 160 objects; **columns:** 3
- **Files:** `table.csv`, `table.parquet`
- **Missing values:** as stored (fillers such as -999 kept)

## Filters

- none

Remake it (add `-d OTHER_DATASET` for the same view of another dataset):

```bash
elynx export-table view.json -o NEW_FOLDER -f csv -f parquet
```
