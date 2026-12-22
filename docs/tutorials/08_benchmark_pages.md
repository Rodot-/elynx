# 8. Read benchmark results in the browser

This tutorial opens the results of `elynx bench` in the dashboard (see {doc}`../dashboard` and
{doc}`../benchmarks`). It needs the dashboard installed (tutorial 7) and a folder of benchmark results; the
pictures use the TRAIN_03_dev pilot, `$ELYNX_OUTPUT_DIR/benchmarks/train03dev`. Nothing in the results is changed.

## 1. Open the results

```bash
elynx ui -b $ELYNX_OUTPUT_DIR/benchmarks/train03dev
```

Or start `elynx ui` without options, click *Open folder…* and choose a folder marked *benchmarks*. The *Benchmarks*
page lists every test: what it measures, when it ran, the code version and the datasets.

## 2. One test as a chart

Click **T3** (classification from features). The chart shows balanced accuracy per model, coloured by run:

- *transfer*: trained on elynx, tested on ELAsTiCC;
- *elynx*: trained and tested on elynx;
- *upper*: trained and tested on ELAsTiCC;
- *guess*: a class-frequency guess.

```{figure} ../_static/dashboard/benchmarks_chart.png
:width: 100%
:alt: T3's balanced accuracy per model and run

T3 on the TRAIN_03_dev pilot.
```

Under the chart's choices, *window*, *level* and *features* are each fixed to one value, so different settings are
never mixed. Change *level* to `broad` to see the broad classes, or pick *(average all)* to average over a label on
purpose. Each bar is the mean over seeds; the line on it shows the lowest and highest. The table under the chart has
the numbers; click a column title to sort it.

Try *Metric* `macro_f1`, or *Colour by* `features` to compare light curves alone (`lc`) with light curves and host
(`lc+host`).

## 3. Gap closed and the survey matrix

Click the **Gap closed** tab: how much of the gap between guessing and training on ELAsTiCC itself is closed by
training on elynx (0 = no better than guessing, 1 = as good as training on ELAsTiCC).

```{figure} ../_static/dashboard/benchmarks_gap.png
:width: 100%
:alt: T3's gap closed per model and feature set

Gap closed for each model and feature set.
```

Then click **T8** in the list and the **Held-out survey × training** tab: each row is a survey whose objects were
held out and tested on, each column what the model was trained on.

Back on **T3**, three more tabs look at the same results another way:

- **Per-class heatmap:** which classes fail for every model (the pale rows at the bottom).
- **Precision vs recall:** a class far below the diagonal is predicted too often, so other objects are being
  called that class.
- **Seed spread:** the dots are runs with different random starts. If two models' dots overlap, the difference
  between them may be chance.

Two more show single objects and thresholds:

- **Confusion matrix:** each row is a true class, each column the class it was put in. Click a cell, for example
  SN Ibc put in SN II, to list those objects; if their dataset is open in the explorer, *Open* shows the light curve.
- **ROC curves:** for one class, how many of its objects are found for each share of other objects wrongly
  flagged. The closer to the top left, the better.

Other tests have their own: **T7** *Forecast error*, **T5nn** and **T6** *Coverage*, **T5** *Score vs redshift*,
**T9** *Unknown classes*, **T10** *Drop per family*, **T1** *elynx vs ELAsTiCC* and **T2** *Feature leakage* (see
{doc}`../dashboard`).

## 4. Report, figures and how it was made

- **Report:** the test's own `report.md`, with an explanation of every number.
- **Figures:** the figures the test saved (T3's confusion matrices); click one to see it larger.
- **How it was made:** the git commit, each dataset's folder and fingerprint, and the full settings, so you can run
  the same test again.

## 5. Into a paper

- **Copy as LaTeX table** copies the table under the chart as a LaTeX `tabular` (it needs `\usepackage{booktabs}`).
  Nothing is saved: paste it into your paper.
- **Copy as code** copies pandas lines that make the same table from `results.json`.
- **PNG** and **SVG** save the chart.
- **Export for a paper…** writes the table and a macro for every number in it (`macros.tex`, for example
  `\elynxTThreeBalancedAccuracyAllRf`), in your journal's style, with a `preview.tex` that checks they compile.
  Rerun it on new results with `elynx export-latex view.json -o DIR` (see "Exporting for a paper" on
  {doc}`../dashboard`).
- The address bar holds the whole view (folder, test, tab and choices), so a link brings it back.

Stop the dashboard with Ctrl-C in the terminal.
