"""The pages in real browsers (Chromium and Firefox), with Playwright.

Run from the elynx folder (see README.md in this folder):

    T=packages/elynx_interactive/tests/browser
    ELYNX_UI_PYTHON=./env/bin/python <browser-env>/bin/python -m pytest --confcutdir $T $T

Screenshots of each page go to ``$ELYNX_UI_SCREENSHOTS`` (if set), for the docs.
"""

import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

HERE = Path(__file__).resolve().parent
TOKEN = "browsertest"


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    py = os.environ.get("ELYNX_UI_PYTHON")
    if not py:
        pytest.skip("set ELYNX_UI_PYTHON to the Python that has elynx installed")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    root = HERE.parents[3]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(root / p)
            for p in ("src", "packages/elynx_data/src", "packages/elynx_interactive/src")
        ),
    }
    env["ELYNX_STATE_DIR"] = str(tmp_path_factory.mktemp("state"))
    env["ELYNX_SETTINGS_DIR"] = str(tmp_path_factory.mktemp("settings"))
    folder = tmp_path_factory.mktemp("ds")
    env["ELYNX_OUTPUT_DIR"] = str(folder)
    proc = subprocess.Popen(
        [py, str(HERE / "serve_tiny.py"), str(port), TOKEN, str(folder)], env=env
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            urllib.request.urlopen(url + "/static/app.js", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.fail("the dashboard did not start")
    yield url
    proc.terminate()
    proc.wait(10)


@pytest.fixture(scope="session", params=["chromium", "firefox"])
def browser(request):
    with playwright.sync_playwright() as p:
        b = getattr(p, request.param).launch()
        yield b
        b.close()


@pytest.fixture
def page(browser, server):
    ctx = browser.new_context(viewport={"width": 1400, "height": 900})
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.errors = errors
    yield pg
    ctx.close()


def shot(page, name, browser):
    d = os.environ.get("ELYNX_UI_SCREENSHOTS")
    if d and browser.browser_type.name == "chromium":
        Path(d).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(d) / f"{name}.png"))


def test_explorer_sky_and_object(page, server, browser):
    page.goto(f"{server}/?token={TOKEN}")
    page.wait_for_selector("#explorer-plot .main-svg", timeout=20000)
    page.wait_for_function(
        "document.querySelector('[role=status]').textContent.includes('160 objects')"
    )
    assert page.locator("nav a[aria-current=page]").inner_text() == "Explorer"
    shot(page, "explorer_sky", browser)
    # open an object the way a click does (WebGL points can't be clicked reliably in headless)
    page.evaluate("import('/static/app.js').then(m => m.openObject('1'))")
    page.wait_for_selector("#object-panel h2:has-text('SNIa-SALT3')")
    page.wait_for_selector("#object-panel h3:has-text('Spectra')")
    page.wait_for_function("document.querySelectorAll('#object-panel .main-svg').length >= 3")
    shot(page, "object_panel", browser)
    # made-up surveys are folded and drawn when opened
    assert page.locator("#object-panel h4:has-text('MUA001')").count() == 0
    page.click("#object-panel summary:has-text('Made-up surveys (1)')")
    page.wait_for_selector("#object-panel h4:has-text('MUA001')")
    assert "%22object%22%3A%221%22" in page.url  # the view, including the object, is in the URL
    assert not page.errors, page.errors


def test_scatter_filter_and_link(page, server, browser):
    page.goto(f"{server}/?token={TOKEN}")
    page.wait_for_selector("#explorer-plot .main-svg", timeout=20000)
    page.select_option("select[aria-label='x axis']", "REDSHIFT_FINAL")
    page.select_option("select[aria-label='y axis']", "HOSTGAL_LOGMASS")
    page.select_option("select[aria-label='Filter column']", "MODEL")
    page.fill("input[aria-label='Filter min or values']", "TDE")
    page.click("button:has-text('Add filter')")
    page.wait_for_function(
        "document.querySelector('[role=status]').textContent.startsWith('30 objects')"
    )
    assert page.locator(".chip").count() == 1
    shot(page, "explorer_scatter", browser)
    # the same link gives the same view in a new page
    url = page.url
    page.goto("about:blank")
    page.goto(url)
    page.wait_for_function(
        "document.querySelector('[role=status]')?.textContent.startsWith('30 objects')"
    )
    assert page.locator("select[aria-label='x axis']").input_value() == "REDSHIFT_FINAL"
    assert not page.errors, page.errors


def test_datasets_page(page, server, browser):
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Datasets')")
    page.wait_for_selector("h2:has-text('TINY_DS')")
    assert page.locator("td:has-text('not added')").count() >= 1  # host images
    shot(page, "datasets", browser)
    page.click("a:has-text('TDE')")
    page.wait_for_function(
        "document.querySelector('[role=status]')?.textContent.startsWith('30 objects')"
    )
    assert not page.errors, page.errors


def test_folder_picker(page, server, browser):
    page.goto(f"{server}/?token={TOKEN}")
    page.wait_for_selector("#explorer-plot .main-svg", timeout=20000)
    page.click("#open-folder")
    page.wait_for_selector("#picker[open] #picker-list button:has-text('TINY_DS')")
    shot(page, "folder_picker", browser)
    page.click("#picker-list button:has-text('TINY_DS')")
    page.click("#picker-open:not([disabled])")
    page.wait_for_function("!document.getElementById('picker').open")
    assert not page.errors, page.errors


def test_benchmarks_page(page, server, browser):
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Benchmarks')")
    page.wait_for_selector("h2:has-text('tiny_bench')")
    page.wait_for_selector("#bench-plot .main-svg", timeout=20000)
    assert page.locator(".dataset-select").is_hidden()  # this page doesn't use a dataset
    # defaults: group by model, colour by run, window fixed to its first value; seeds averaged
    assert page.locator("select[aria-label='Group by']").input_value() == "model"
    assert page.locator("select[aria-label='Colour by']").input_value() == "run"
    assert page.locator("select[aria-label='window']").input_value() == "all"
    page.wait_for_function(
        "document.querySelector('[role=status]').textContent.includes('mean of 3 rows')"
    )
    assert page.locator(".bench-table tbody tr").count() == 6
    shot(page, "benchmarks_chart", browser)
    # average over the window on purpose: 6 rows per bar
    page.select_option("select[aria-label='window']", "*")
    page.wait_for_function(
        "document.querySelector('[role=status]').textContent.includes('mean of 6 rows')"
    )
    # the view is in the link
    url = page.url
    page.goto("about:blank")
    page.goto(url)
    page.wait_for_function(
        "document.querySelector('[role=status]')?.textContent.includes('mean of 6 rows')"
    )
    # custom view, report (raw HTML not run), figures, provenance
    page.click("[role=tab]:has-text('Gap closed')")
    page.wait_for_selector("#bench-gap-plot .main-svg")
    shot(page, "benchmarks_gap", browser)
    page.click("[role=tab]:has-text('Report')")
    page.wait_for_selector(".report table")
    assert page.locator(".report script").count() == 0
    page.wait_for_function("document.querySelector('.report img')?.naturalWidth > 0")
    page.click("[role=tab]:has-text('Figures (1)')")
    page.wait_for_selector(".gallery img")
    page.click("[role=tab]:has-text('How it was made')")
    page.wait_for_selector("td:has-text('abc1234')")
    # T8's matrix
    page.click("table.tests a:has-text('T8')")
    page.click("[role=tab]:has-text('Held-out survey')")
    page.wait_for_selector("#bench-matrix-plot .main-svg")
    shot(page, "benchmarks_matrix", browser)
    assert not page.errors, page.errors


def test_no_token(page, server):
    r = page.goto(server + "/")
    assert r.status == 401


def test_javascript_syntax():
    """Every module parses (Node ships with Playwright; no npm needed)."""
    import shutil
    import sys

    node = shutil.which("node") or str(Path(sys.prefix) / "bin" / "node")
    if not Path(node).exists():
        pytest.skip("no node")
    static = HERE.parents[1] / "src" / "elynx_interactive" / "static"
    for f in [*static.glob("*.js"), *static.glob("views/*.js")]:
        r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, f"{f.name}: {r.stderr}"
