# 11. Work with an assistant

This tutorial connects an assistant (Claude Code here) to the dashboard and lets it do exactly one kind of
thing. It needs the dashboard (tutorial 7) and an assistant that can run `curl` or make HTTP requests. See
"Settings and assistants" on {doc}`../dashboard`.

## 1. Start the dashboard and give the assistant its instructions

```bash
elynx ui -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev
elynx ui --agent-skill > ~/.claude/skills/elynx-dashboard/SKILL.md   # once (make the folder first)
```

The first command prints, besides the page's address, the connection file for assistants
(`~/.local/state/elynx/ui/agent.json`). The second saves the instructions where Claude Code finds them.

## 2. Ask it to look and show

With no box ticked, ask the assistant something like *"In the dashboard, which class has the most objects above
redshift 1? Show me them on the explorer."* It reads the dataset through the API and changes your page: a bar says
"Changed by an assistant", with its note and an *Undo* button.

## 3. Watch a refusal

Ask it to *"save the current run file as tutorial_run"*. It has no permission yet: it gets
`permission denied: edit_run_files` and tells you so, and your page shows a bar naming the box it needs, with a
link to Settings.

## 4. Allow exactly one thing

Open **Settings**. Tick *Allow agents to write files or run commands* (it asks once), then tick only *Edit run
files*. Ask again: the file is saved. Anything else that writes or runs is still refused; replacing an existing
file also needs *Delete or overwrite*.

```{figure} ../_static/dashboard/settings.png
:width: 100%
:alt: The Settings page with the main box and one box per kind of action

The Settings page with the main box and *LaTeX and paper exports* ticked.
```

## 5. Check what it did

The bottom of the Settings page lists every action the assistant took that wrote or ran something, and every
refusal. Untick the main box to take everything back at once.

The boxes stop an assistant that uses the dashboard as intended; they aren't a sandbox (see the dashboard page).
Keep your assistant's own permission settings on as well.
