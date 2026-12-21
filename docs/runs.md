# Long runs: `elynx runs`

Making a dataset or running a benchmark can take hours. elynx keeps a record of every long run on the machine, so
any terminal, the dashboard's *Runs* and *New run* pages ({doc}`dashboard`) and later an assistant
([#144](https://github.com/Rodot-/elynx/issues/144)) can see what is running, follow it, stop it or continue it,
even if the window that started it is long gone.

## Start a run that keeps going

```bash
elynx runs start -- generate -c my_run.yaml -o $ELYNX_OUTPUT_DIR/MY_DATASET
elynx runs start --memory 30G --cpus 16 -- bench classify -c my_bench.yaml
```

Everything after `--` is a normal elynx command. The run is started in the background, detached from your
terminal: closing the terminal (or the SSH connection) doesn't stop it. Its full output goes to the run's log.

- **Limits:** `--memory` and `--cpus` cap what the run may use, and `--nice` (default 10) lowers its priority.
  There are no caps unless you give them. They need systemd (most Linux desktops and servers); without systemd the
  run still starts detached, without caps.
- **Resource check:** before starting, elynx compares what the run needs with what this machine has free: disk
  space where it will write, memory and cores against the caps asked for. If something doesn't fit, it lists the
  problems and asks whether to start anyway; answer no to go back and change the run. `--yes` skips the question.
  The estimate is rough and the same as the dashboard's (`elynx.estimate`; see "How the estimates are made" on
  {doc}`dashboard`): for `generate`, 0.3 MB per object for the real surveys with FITS and Parquet (about half in
  Parquet only) plus the made-up surveys and spectra in the run file; for the `add-*` commands, the objects in the
  dataset times a measured size per object. Rate and tempered class sizes are taken from cached pilot runs
  (`elynx yields`), or as an even split when there are none yet.
- **Logging out:** on systemd machines, runs survive closing a terminal. To also survive *logging out*, turn on
  "lingering" once: `loginctl enable-linger`.
- **Which commands:** `generate`, the `add-*` commands, `yields`, `checksums`, `subset`, the exports, `alerts`,
  `visit-stamps`, `package-zenodo`, `rebuild` and every `bench` command.
- **What a run records for later estimates:** each class `generate` finishes records its time and workers, and
  every run records its peak memory (its own and its largest worker's) when it ends. The dashboard's estimates use
  the newest of these.

These commands are recorded even when you run them directly in a terminal (`elynx generate ...`). They then stop
when the terminal closes, as before, but other sessions can still see and cancel them.

## Follow, stop and continue

```bash
elynx runs list               # running (and interrupted) runs; --all for past ones too
elynx runs show RUN           # command, folder, state and recent progress
elynx runs logs RUN -n 50     # the end of its log
elynx runs cancel RUN         # stop it, from any terminal (--now or --after-step to choose how)
elynx runs resume RUN         # continue an interrupted or cancelled run where it stopped
elynx runs prune --older-than 30   # forget runs that ended more than 30 days ago
```

`RUN` is the run's id, or any unique start of it (`elynx runs list` shows the ids).

The dashboard's *Runs* page shows the same runs in the browser, live, with their progress, resources and logs, and
tells you when one ends (see {doc}`dashboard`).

| State | Meaning |
|---|---|
| `running` | Its process is alive and sends a heartbeat every 30 s |
| `stopping` | Asked to stop after its current step; still running until then |
| `unresponsive` | Its process exists but sent no heartbeat for 5 minutes (busy, stuck or paused) |
| `finished` / `failed` | It ended on its own (exit code in `elynx runs show`) |
| `cancelled` | It was stopped by `elynx runs cancel` (or Ctrl-C) |
| `interrupted` | Its process is gone without an ending: a crash, a reboot or a kill |
| `elsewhere` | It runs on another machine sharing the same records; check it there |

- **Cancel**, by default, stops the run at once (`SIGTERM`) and records `cancelled`. The class it was working on
  is incomplete and is made again by `resume`. If it hasn't stopped after `--wait` seconds (default 120), it is
  killed; `--force` kills it at once.
- **Cancel after the current step** instead (setting `runs.cancel: after_step`, or `--after-step`): the run
  finishes what it is working on, then stops cleanly. For `generate` a step is one class, so this can take many
  minutes; `elynx runs list` shows `stopping` meanwhile. Commands without steps stop at once.
- **Resume** works for `generate` and `add-survey`, which already know how to continue (`--resume`). The finished
  classes are kept and the rest is made again, as a new run with its own record. Other commands are simply started
  again.
- **One writer per dataset:** while a run writes to a dataset folder (`generate -o`, `add-* -d`), a second command
  that would write to the same folder is refused with a message naming the run, so two runs can't mix their
  files.

## Settings

```bash
elynx settings show                          # every setting, its value and what it does
elynx settings set runs.cancel after_step    # change one
elynx settings reset runs.cancel             # back to the default
```

| Setting | Default | Meaning |
|---|---|---|
| `runs.state_dir` | empty (`~/.local/state/elynx`) | Where the run records are kept |
| `runs.cancel` | `now` | How `elynx runs cancel` stops a run: `now` or `after_step` |
| `runs.check_resources` | `true` | Check free disk, memory and cores before `elynx runs start` and ask when short |
| `ui.auto_filter_missing` | `true` | Dashboard explorer: hide missing values of the plotted columns with a `missing(COLUMN)` filter |
| `ui.max_faded_points` | `50000` | Dashboard explorer: at most this many faded points are drawn (a random sample) |

Settings are stored per user in `~/.config/elynx/settings.yaml` (or `$XDG_CONFIG_HOME/elynx/`; set
`ELYNX_SETTINGS_DIR` to use another folder). The dashboard's Settings page will show the same settings.

## Where the records are

One small folder per run in `~/.local/state/elynx/runs/` (or `$XDG_STATE_HOME/elynx/runs/`). To use another place,
for example a shared disk, set `runs.state_dir`, or `ELYNX_STATE_DIR` (which wins over the setting). Set
`ELYNX_NO_RUN_REGISTRY=1` to turn recording off.

| File | Contents |
|---|---|
| `run.json` | The command, working and output folders, machine, user, process ids, start time, elynx version |
| `events.jsonl` | Progress, one JSON line per event (class started, objects kept so far, class done, step started, benchmark results written, end) |
| `heartbeat` | Touched every 30 s while the run is alive |
| `log.txt` | The run's log messages |
| `output.txt` | Everything it printed (runs started with `elynx runs start`) |
| `status.json` | How it ended: state, exit code, time, error |
| `stop_requested` | Present when it was asked to stop after its current step |

Pruning deletes only these records, never the datasets or results the runs made.
