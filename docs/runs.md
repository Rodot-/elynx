# Long runs: `elynx runs`

Making a dataset or running a benchmark can take hours. elynx keeps a record of every long run on the machine, so
any terminal, and later the dashboard ([#144](https://github.com/Rodot-/elynx/issues/144)) or an assistant, can
see what is running, follow it, stop it or continue it, even if the window that started it is long gone.

## Start a run that keeps going

```bash
elynx runs start -- generate -c my_run.yaml -o $ELYNX_OUTPUT_DIR/MY_DATASET
elynx runs start --memory 30G --cpus 16 -- bench classify -c my_bench.yaml
```

Everything after `--` is a normal elynx command. The run is started in the background, detached from your
terminal: closing the terminal (or the SSH connection) doesn't stop it. Its full output goes to the run's log.

- **Limits:** `--memory` and `--cpus` cap what the run may use, and `--nice` (default 10) lowers its priority.
  These need systemd (most Linux desktops and servers). Without systemd the run still starts detached, without
  caps.
- **Logging out:** on systemd machines, runs survive closing a terminal. To also survive *logging out*, turn on
  "lingering" once: `loginctl enable-linger`.
- **Which commands:** `generate`, the `add-*` commands, `checksums`, `subset`, the exports, `alerts`,
  `visit-stamps`, `package-zenodo`, `rebuild` and every `bench` command.

These commands are recorded even when you run them directly in a terminal (`elynx generate ...`). They then stop
when the terminal closes, as before, but other sessions can still see and cancel them.

## Follow, stop and continue

```bash
elynx runs list               # running (and interrupted) runs; --all for past ones too
elynx runs show RUN           # command, folder, state and recent progress
elynx runs logs RUN -n 50     # the end of its log
elynx runs cancel RUN         # stop it cleanly, from any terminal
elynx runs resume RUN         # continue an interrupted or cancelled run where it stopped
elynx runs prune --older-than 30   # forget runs that ended more than 30 days ago
```

`RUN` is the run's id, or any unique start of it (`elynx runs list` shows the ids).

| State | Meaning |
|---|---|
| `running` | Its process is alive and sends a heartbeat every 30 s |
| `unresponsive` | Its process exists but sent no heartbeat for 5 minutes (busy, stuck or paused) |
| `finished` / `failed` | It ended on its own (exit code in `elynx runs show`) |
| `cancelled` | It was stopped by `elynx runs cancel` (or Ctrl-C) |
| `interrupted` | Its process is gone without an ending: a crash, a reboot or a kill |
| `elsewhere` | It runs on another machine sharing the same records; check it there |

- **Cancel** asks the run to stop (`SIGTERM`). It stops at once and records `cancelled`; the class it was working
  on is incomplete and is made again by `resume`. If
  it hasn't stopped after `--wait` seconds (default 120), it is killed. `--force` kills it at once.
- **Resume** works for `generate` and `add-survey`, which already know how to continue (`--resume`). The finished
  classes are kept and the rest is made again, as a new run with its own record. Other commands are simply started
  again.
- **One writer per dataset:** while a run writes to a dataset folder (`generate -o`, `add-* -d`), a second command
  that would write to the same folder is refused with a message naming the run, so two runs can't mix their
  files.

## Where the records are

One small folder per run in `~/.local/state/elynx/runs/` (or `$XDG_STATE_HOME/elynx/runs/`). Set
`ELYNX_STATE_DIR` to use another place, for example a shared disk. Set `ELYNX_NO_RUN_REGISTRY=1` to turn recording
off.

| File | Contents |
|---|---|
| `run.json` | The command, working and output folders, machine, user, process ids, start time, elynx version |
| `events.jsonl` | Progress, one JSON line per event (class started, objects kept so far, class done, end) |
| `heartbeat` | Touched every 30 s while the run is alive |
| `log.txt` | The run's log messages |
| `output.txt` | Everything it printed (runs started with `elynx runs start`) |
| `status.json` | How it ended: state, exit code, time, error |

Pruning deletes only these records, never the datasets or results the runs made.
