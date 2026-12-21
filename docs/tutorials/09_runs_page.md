# 9. Follow a run in the browser

This tutorial starts a small run in the background and follows it on the dashboard's *Runs* page (see
{doc}`../dashboard` and {doc}`../runs`). It needs the dashboard installed (tutorial 7). It makes a small dataset in
your output folder; delete it afterwards if you don't want it.

## 1. Start a run that keeps going

```bash
elynx runs start -- generate --class SNIa-SALT3 --class TDE --class SLSN-I --n 200 --jobs 2 \
    --format parquet -o $ELYNX_OUTPUT_DIR/RUNS_TUTORIAL
```

`elynx runs start` starts the command in the background and prints its id. The run keeps going if you close the
terminal. Three classes of 200 objects take a few minutes on two cores.

## 2. Open the Runs page

```bash
elynx ui
```

Click **Runs**. The run is under *Going now*, with its progress and a rough time left. Click it to see:

- its progress per class (objects kept so far, out of the class's target);
- the memory and CPU it uses;
- its log, growing as the run goes;
- buttons to cancel it, and the same actions as commands for a terminal.

```{figure} ../_static/dashboard/runs.png
:width: 100%
:alt: The Runs page with one run open

The Runs page with one run open.
```

Click *Turn on browser notifications* and allow them, to hear about the run in other tabs too.

## 3. Close the browser, come back

Close the tab, or stop `elynx ui` with Ctrl+C. The run doesn't notice. Start `elynx ui` again and open *Runs*: the
run is still there, further along. The link in the address bar opens the same run.

## 4. Cancel and resume

Click *Cancel after the current class* and confirm. The run shows *stopping* until its current class is written,
then *cancelled*, and a message says so. Click *Resume…*: the dialog shows the command and the limits (half of this
machine); confirm, and a new run continues with the next class and shows under *Going now*.

The same actions work from a terminal: `elynx runs cancel --after-step RUN` and `elynx runs resume RUN` (the
*Commands* list has them ready to copy).

## 5. History

When it has finished, the run moves to *History*. *Show* filters by state, and *Search* by command or folder.
Benchmark runs (`elynx bench`) show here too, with *Open results* buttons for each test they wrote.
