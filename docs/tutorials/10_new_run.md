# 10. Make a run file and start it in the browser

This tutorial makes a small run file on the dashboard's *New run* page, checks its estimate, saves it and starts it
(see {doc}`../dashboard`). It needs the dashboard installed (tutorial 7). It makes a small dataset in your output
folder; delete it afterwards if you don't want it.

## 1. Open the page

```bash
elynx ui
```

Click **New run**. The form starts from the defaults (`configs/default.yaml`).

## 2. Start from a run file and change it

Under *Start from*, pick `configs/runs/test_100.yaml` and click *Load*: 100 objects for every transient class. Then
change, under *Common settings*:

- `classes`: `[SNIa-SALT3, TDE, SLSN-I]`
- `format`: `parquet`
- `jobs`: `2`

Changed fields are marked. *Check* says "No mistakes found"; try typing `paraquet` for `format` to see a mistake
reported, then put it back.

## 3. Read the estimate

*Estimate* shows the objects (300), the disk space, the time with 2 workers and the memory, each as a range. The
notes under it say where each number comes from. *Run file text* shows the file as it will be saved, and *Changes
from the start point* lists the three changes.

```{figure} ../_static/dashboard/builder.png
:width: 100%
:alt: The New run page with an estimate, the saved file and the form for elynx generate

The estimate, the saved file and the form for `elynx generate`.
```

## 4. Save it

Type a file name, for example `tutorial_run`, and click *Save run file*. It goes to
`$ELYNX_OUTPUT_DIR/run_files/tutorial_run.yaml`. Saving again with the same name asks before replacing it.

## 5. Start it

Under *2. Start a run*, `elynx generate` is picked, with the saved file and an output folder
(`$ELYNX_OUTPUT_DIR/tutorial_run`) filled in. The limits are half of this machine. Click *Check and start…*: the
dialog shows the exact command, the estimate and whether there is room. Click *Start*.

The page switches to *Runs* with the new run open (tutorial 9). Three classes of 100 objects take a few minutes on
two cores. When it has finished, *Open the dataset* shows it in the explorer.

## 6. Class sizes from rates

With `class_sizes.mode: rate` or `tempered`, class sizes depend on how many objects of each class pass the trigger,
which a short pilot run measures. Until then the estimate uses an even split and says so. *Measure class sizes now…*
starts `elynx yields` with the saved file; when it has finished, the estimate shows the real sizes.
