# Browser tests

These drive the dashboard in Chromium and Firefox with [Playwright](https://playwright.dev/python/). Playwright
lives in its own small environment, because installing it into elynx's environment would change many of its
libraries; the dashboard itself runs with elynx's Python (`ELYNX_UI_PYTHON`).

One-time setup (conda-forge only):

```bash
mamba create -p ENV_FOLDER -c conda-forge --override-channels python=3.12 playwright-python pytest
PLAYWRIGHT_BROWSERS_PATH=BROWSER_FOLDER ENV_FOLDER/bin/playwright install chromium firefox
```

Run, from the elynx folder:

```bash
PLAYWRIGHT_BROWSERS_PATH=BROWSER_FOLDER ELYNX_UI_PYTHON=./env/bin/python \
  ENV_FOLDER/bin/python -m pytest -p no:cacheprovider \
  --confcutdir packages/elynx_interactive/tests/browser packages/elynx_interactive/tests/browser
```

Each test runs in both browsers. Set `ELYNX_UI_SCREENSHOTS=FOLDER` to save screenshots (Chromium), which the docs
use. The tests use a tiny made-up dataset (`tests/conftest.py`); nothing real is read or changed.
