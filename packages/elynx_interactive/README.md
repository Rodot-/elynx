# elynx_interactive

The elynx dashboard: explore a dataset in your browser (`elynx ui`). Read-only in this version. See the docs page
"The dashboard" (`docs/dashboard.md`) and issue #144 for the plan.

```bash
conda install -c conda-forge fastapi-core uvicorn psutil
pip install -e packages/elynx_interactive --no-deps
elynx ui -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev
```

Tests: `pytest packages/elynx_interactive/tests` (API and static files); browser tests in Chromium and Firefox:
`tests/browser/README.md`. Third-party code: `THIRD_PARTY.md`.
