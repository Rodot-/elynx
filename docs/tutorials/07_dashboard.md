# 7. Explore a dataset in the browser

This tutorial looks at the dataset from tutorial 1 (`$ELYNX_OUTPUT_DIR/ELYNX_TUTORIAL`) with the dashboard,
`elynx ui` (see {doc}`../dashboard`). It takes about 10 minutes and changes nothing. Any other dataset works the same
way; the pictures below show TRAIN_03_dev.

Steps 2 to 5 and 8, and the link in step 6, are also browser tests (`packages/elynx_interactive/tests/browser`, run
in Firefox and Chromium); the code and export commands of steps 6 and 7 are checked by the API tests. Selecting
with the lasso (step 7) is not tested automatically.

## 1. Install and start

Once, in the elynx environment:

```bash
conda install -c conda-forge fastapi-core uvicorn psutil
pip install -e packages/elynx_interactive --no-deps
```

Then start it without naming a dataset:

```bash
elynx ui
```

It prints an address ending in `?token=...` and opens it in your browser. On a computer without a screen, add
`--no-browser` and use the `ssh -L` line it prints.

## 2. Open the dataset

With no dataset given, the page opens a folder picker at `$ELYNX_OUTPUT_DIR`. Dataset folders are marked *dataset*.
Click `ELYNX_TUTORIAL`, then **Open this dataset**.

```{figure} ../_static/dashboard/folder_picker.png
:width: 90%
:alt: The folder picker listing the datasets in ELYNX_OUTPUT_DIR

The folder picker. Later, the *Open dataset…* button at the top brings it back.
```

## 3. Every object on the sky

The **Explorer** page opens with every object on a sky map, coloured by broad class. The line above the plot says
how many objects there are (300 for the tutorial dataset).

```{figure} ../_static/dashboard/explorer_sky.png
:width: 100%
:alt: Objects on a sky map coloured by broad class

All objects on the sky. Hover a point for a summary; drag to zoom; double-click to zoom out.
```

Try *Colour by* → `Class (model) (MODEL)` to see the classes themselves, then set it back to the broad class.

## 4. Any column against any other

Set *x axis* to `Redshift (as reported) (REDSHIFT_FINAL)` and *y axis* to `Host stellar mass (HOSTGAL_LOGMASS)`.
Then add a filter: choose `Class (model) (MODEL)` as the *Filter* column, type `TDE` and press **Add filter**. Only
the TDEs remain, and the line above the plot gives their number. Remove the filter with the × on its chip.

```{figure} ../_static/dashboard/explorer_scatter.png
:width: 100%
:alt: Redshift against host mass for three broad classes

Redshift against host mass. Here the filter is on the broad class (`SNIa,TDE,SLSN`); text filters take several
values separated by commas.
```

Number filters take a minimum, a maximum or both: for example `REDSHIFT_FINAL` with max `0.1` keeps the nearby
objects.

## 5. One object

Click a point. Its panel opens on the right: the light curves in each survey (most-observed first), with the
noiseless flux as a line; under them, folded, the made-up surveys; then the host's spectrum and images and every
value of the object (*All values*, with a search box).

```{figure} ../_static/dashboard/object_panel.png
:width: 100%
:alt: The panel of one Type Ia supernova next to the scatter plot

One Type Ia supernova. Filled points are detections; click *not detected* in a legend to show the other points.
```

Open *Made-up surveys (N)* to draw the same object as the made-up surveys saw it.

## 6. Keep and share what you see

- **The address bar** now holds the whole view, including the open object. Copy it, open it in a new tab: the same
  view comes back.
- **Copy as code** (above the plot) copies a Python script that makes the same plot with `elynx_data`. Paste it into
  a notebook and run it.
- **PNG**, **SVG** or **Standalone HTML** save the plot.

## 7. Select objects and export them

In the plot's toolbar, choose the box or lasso tool and draw around some points. The shape becomes a filter chip,
`box(...)` or `lasso(...)`, so only the objects inside remain (all of them, not only those drawn). The bar under the
plot shows how many objects pass the filters:

1. **Download ids** saves `selection_ids.txt`.
2. **Export data…** exports those objects. Tick *ELAsTiCC-style alerts*, keep the name, and press
   *Start export*: after you confirm, it runs in the background. It first makes a dataset of only these objects
   (`SUBSET`), then the alerts from it, in `$ELYNX_OUTPUT_DIR/exports/data/<name>/`. The *Runs* page shows it; see
   {doc}`../sharing` for the formats.

   The same in a terminal:

   ```bash
   elynx export-selection $ELYNX_OUTPUT_DIR/ELYNX_TUTORIAL -o MY_EXPORT --ids selection_ids.txt --format alerts
   ```
3. **Export table…** writes chosen columns of those objects as a table. Keep the folder the first dialog offers, tick
   *Parquet* and *FITS* next to *CSV*, and press *Export*: a progress bar shows it being written, then the files are
   listed. The folder also has `README.md`, which says which filters and new columns made the table.

## 8. The Datasets page

Click **Datasets** at the top. It lists the dataset's facts, which optional parts it has, and its classes. A
missing part (for example host images, before tutorial 6) shows the command that adds it. Click a class to go back
to the explorer with only that class. At the bottom, *How it was made* shows the recipe and the `elynx rebuild`
command.

```{figure} ../_static/dashboard/datasets.png
:width: 100%
:alt: The Datasets page

The Datasets page of TRAIN_03_dev.
```

Stop the dashboard with Ctrl-C in the terminal. Nothing in the dataset has changed.
