# Explorer enhancements (#154)

Plan and notes for PR #156; part of the dashboard (see DASHBOARD_PLAN.md).

## Plan
- Missing values: rules table in elynx_data/missing.py (NaN/null always; -999 host columns; -9 spec-z and
  spectrum columns; measured on TRAIN_03_dev). Auto chips "missing(COL)" for plotted columns; setting
  ui.auto_filter_missing (default on).
- Computed columns: dropdown builder (a, operator, b or number, c for cond), JSON expression tree evaluated
  server-side with numpy; stored in the view; usable in x, y, colour, filters.
- Lasso/box: become filter chips lasso(x, y, HASH) with the polygon in plotted coordinates, applied to all
  objects server-side.
- Filter states on / faded / off.
- Object panel: DS9-like image scales and limits; truth curves shown / faded / hidden.
- Export panel (item 6): after #155 (step 7b) merges; table exports + #155's dialog.
- Done (first commit): object panel, items 4 and 5 (static/imagescale.js, state.display).
- Done: elynx_data/missing.py (rules per column pattern; checked against every TRAIN_03_dev column: no -9/-99/-999 filler left uncovered).
- Part 2 (branch explorer-filters, on top of #155): viewdata.py (View: computed columns, masks for on/faded,
  missing via elynx_data.missing, regions in plotted coordinates incl. the server's Mollweide), Dataset.points
  takes computed and returns faded (≤50k), Dataset.ids; routes /api/datasets/{i}/ids, /api/explorer/operators,
  /api/explorer/computed, /api/settings/ui (PUT user only); setting ui.auto_filter_missing; codegen rewritten
  (num(), cmp(), plotted/in_box/in_lasso helpers; test checks the script finds the same count).
- Next: part 3 = export panel (item 6): table exports (CSV/Parquet/FITS/ECSV) of chosen and computed columns.

## Part 3 plan (item 6: export panel; also item 2's "export new columns to new tables")
- "Export table…" in the explorer (toolbar and the bar under the plot): choose columns (search; preselected
  SNID, MODEL, plotted and new columns), which objects (those passing the filters; optionally the faded ones too),
  formats (CSV, Parquet, FITS, ECSV), name and folder ($ELYNX_OUTPUT_DIR/exports/tables/<name>/).
- Writes a new folder only (never the dataset): one file per format, plus view.json and README.md describing
  the filters and new columns. Overwrite warning first; data_exports box (+ delete_overwrite) for assistants.
- elynx export-table VIEW.json -o DIR -f FORMAT remakes it (for another dataset too, as export-latex).
- The same panel links to Export data… (#155) for dataset formats.
- Item 2 note: New column… limits columns by type (text only in = and ≠).
- Decisions (2026-12-21, PR #158): direct write with a progress bar (job polled at /api/exports/table/jobs/ID),
  a recorded `elynx export-table` run above DIRECT_CELLS = 5e6; fillers kept unless "missing as empty"; type check
  in New column; a Choose-a-folder dialog first (default exports/tables); faded objects optional with warnings
  (also when no filter is on).
