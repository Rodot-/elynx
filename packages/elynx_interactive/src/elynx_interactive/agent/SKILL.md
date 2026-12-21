---
name: elynx-dashboard
description: Use the elynx dashboard (elynx ui) through its HTTP API to look at simulated light-curve datasets, benchmark results and runs, show the user something on their screen, and (only when the user has allowed it on the Settings page) save run files or start, cancel and resume runs. Use when the user asks about an elynx dataset, benchmark or run while the dashboard is open, or asks you to show them something in it.
---

# Using the elynx dashboard

The user runs `elynx ui`. It serves a local web page and an HTTP API on `127.0.0.1`. You talk to the
API with your own *agent token*; the user's browser has a different one.

## Connect

1. Read the connection file (only the user can read it):
   `~/.local/state/elynx/ui/agent.json` (or `$ELYNX_STATE_DIR/ui/agent.json`). It has `url`, `header`
   and `token`. If it is missing, the dashboard isn't running: ask the user to start `elynx ui`.
2. Send the token in the header on every request:
   ```bash
   curl -s -H "X-Elynx-Agent-Token: $TOKEN" "$URL/api/agent/help"
   ```
3. `GET /api/agent/help` says what you may do right now. `GET /api/openapi.json` lists every route.

## What you can always do

- **Read** anything the pages show (every `GET /api/...`): open datasets (`/api/datasets`), a
  dataset's summary and columns, objects (`/api/datasets/{i}/objects/{snid}`), benchmark results,
  runs and their logs, the run builder's settings and estimates. A few reads are `POST` because they
  take a body (`/points`, `/code`, `/api/builder/check`, `/api/launch/preview`); they change nothing.
- **Show the user something:** `PUT /api/view` with `{"view": {...}, "note": "why"}` changes what
  their open page shows (page, dataset, object, plot axes, benchmark chart...). They see your note
  and can undo it. `GET /api/view` gives what is on screen now; change only the keys you need.

## What needs the user's permission

Writing files and running commands need the main box and one box per action on the dashboard's
**Settings** page: LaTeX and paper exports, data exports, edit run files, start dataset runs, start
benchmark runs, cancel or resume runs, delete or overwrite.

When a request is refused you get `403` with `permission denied: <key>`. Then:

- Tell the user which box it needs and why you want it. Don't retry in a loop.
- **Don't work around it** (for example by running `elynx` in a terminal, editing
  `agent_permissions.yaml` or using the browser's token) unless the user tells you to.
- You can never change the boxes yourself; only the user's browser can.

Starting a run (`POST /api/launch`) also needs `"confirmed": true`. Before sending it, show the user
the command and estimate from `POST /api/launch/preview` and ask them.

Every write or run action, and every refusal, is logged and shown to the user on the Settings page.
