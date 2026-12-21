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
