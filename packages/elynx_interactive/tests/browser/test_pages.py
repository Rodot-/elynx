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
    os.environ["ELYNX_UI_TEST_FOLDER"] = str(folder)  # test_runs_page finishes the fake run
    os.environ["ELYNX_UI_TEST_STATE"] = env["ELYNX_STATE_DIR"]
    os.environ["ELYNX_UI_TEST_SETTINGS"] = env["ELYNX_SETTINGS_DIR"]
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
        # screenshots go in the docs: show generic folders and machine names, not the test's
        swap = {
            os.environ.get("ELYNX_UI_TEST_FOLDER", "-"): "$ELYNX_OUTPUT_DIR",
            os.environ.get("ELYNX_UI_TEST_STATE", "-"): "~/.local/state/elynx",
            os.environ.get("ELYNX_UI_TEST_SETTINGS", "-"): "~/.config/elynx",
            socket.gethostname(): "mymachine",
        }
        page.evaluate(
            """swap => {
                const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
                for (let n = w.nextNode(); n; n = w.nextNode()) {
                    for (const [a, b] of Object.entries(swap)) {
                        n.nodeValue = n.nodeValue.split(a).join(b);
                    }
                }
                for (const i of document.querySelectorAll("input[type=text]")) {
                    for (const [a, b] of Object.entries(swap)) i.value = i.value.split(a).join(b);
                }
            }""",
            swap,
        )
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
    # the TDE filter, and missing(HOSTGAL_LOGMASS) added for the plotted host column
    assert page.locator(".filters .chip").count() == 2
    assert page.locator(".chip em:has-text('missing(HOSTGAL_LOGMASS)')").count() == 1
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


def test_filters_columns_and_regions(page, server, browser):
    """#154: a computed column, filter states, an automatic missing filter and a box filter."""
    page.goto(f"{server}/?token={TOKEN}")
    page.wait_for_selector("#explorer-plot .main-svg", timeout=20000)
    page.select_option("select[aria-label='x axis']", "REDSHIFT_FINAL")
    page.wait_for_function(
        "document.querySelector('[role=status]').textContent.includes('160 objects')"
    )
    page.click("button:has-text('New column')")
    page.fill("dialog.newcol input[aria-label='New column name']", "zz")
    page.select_option("dialog.newcol select[aria-label='a']", "REDSHIFT_FINAL")
    page.select_option("dialog.newcol select[aria-label='Operation']", "*")
    page.select_option("dialog.newcol select[aria-label='b']", "#")
    page.fill("dialog.newcol input[aria-label='b number']", "2")
    page.click("dialog.newcol button:has-text('Add column')")
    page.wait_for_selector(".filters.computed .chip:has-text('zz = REDSHIFT_FINAL × 2')")
    page.wait_for_selector("#explorer-plot .main-svg")
    page.select_option("select[aria-label='y axis']", "zz")
    page.select_option("select[aria-label='Filter column']", "zz")
    page.fill("input[aria-label='Filter min or values']", "1")
    page.click("button:has-text('Add filter')")
    status = "document.querySelector('[role=status]').textContent"
    page.wait_for_function(
        f"!{status}.startsWith('160 objects') && !{status}.startsWith('Loading')"
    )
    n_on = int(page.locator("p.status").inner_text().split()[0])
    assert 0 < n_on < 160
    assert page.locator(".selbar strong").inner_text() == f"{n_on} pass the filters"
    # on -> faded: every object is drawn again, those failing it faded
    page.click(".filters .chip button.state:has-text('on')")
    page.wait_for_function(f"{status}.includes('faded (they fail a faded filter)')")
    assert page.locator(".filters .chip.state-faded").count() == 1
    page.click(".filters .chip button.state:has-text('faded')")  # -> off
    page.wait_for_function(f"{status}.startsWith('160 objects')")
    # a box drawn on the plot becomes a filter on every object
    page.evaluate("""() => document.getElementById('explorer-plot').emit('plotly_selected',
        { range: { x: [0, 0.5], y: [0, 1] } })""")
    page.wait_for_selector(".filters .chip:has-text('box(REDSHIFT_FINAL, zz, ')")
    page.wait_for_function(
        f"!{status}.startsWith('160 objects') && !{status}.startsWith('Loading')"
    )
    assert "%22computed%22" in page.url  # computed columns and filters are in the link
    shot(page, "explorer_filters", browser)
    page.click(".selbar button:has-text('box/lasso filter')")
    page.wait_for_function(f"{status}.startsWith('160 objects')")
    # automatic missing filter: removing it keeps it removed
    page.select_option("select[aria-label='Colour by']", "HOSTGAL_LOGMASS")
    page.wait_for_selector(".chip em:has-text('missing(HOSTGAL_LOGMASS)')")
    page.click("button[aria-label='Remove filter missing(HOSTGAL_LOGMASS)']")
    page.wait_for_function(f"!{status}.startsWith('Loading')")
    assert page.locator(".chip em:has-text('missing(HOSTGAL_LOGMASS)')").count() == 0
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


def test_export_data_dialog(page, server, browser):
    """Datasets page: Export data… shows the plan and asks before starting (not started here)."""
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Datasets')")
    page.click("button:has-text('Export data')")
    page.wait_for_selector("dialog.export[open] :text('Choose one or more formats')")
    assert page.locator("dialog.export button:has-text('Start export')").is_disabled()
    page.locator("dialog.export input[value=seldon]").check()
    page.wait_for_selector("dialog.export .export-summary code:has-text('export-selection')")
    assert "steps: seldon" in page.locator("dialog.export .export-summary").inner_text()
    shot(page, "export_data", browser)
    page.click("dialog.export button:has-text('Start export')")
    page.wait_for_selector("dialog.confirm[open] pre:has-text('--format seldon')")
    page.click("dialog.confirm button:has-text('Go back')")
    assert page.locator("dialog.confirm").count() == 0
    assert not page.errors, page.errors


def test_export_table_dialog(page, server, browser):
    """#154 part 3: Export table… asks for a folder, previews, writes with a progress bar."""
    page.goto(f"{server}/?token={TOKEN}")
    page.wait_for_selector("#explorer-plot .main-svg", timeout=20000)
    page.click("button:has-text('Export table')")
    page.wait_for_selector("dialog.choose-folder[open] h2:has-text('Choose a folder')")
    page.click("dialog.choose-folder button:has-text('Use this folder')")
    page.wait_for_selector("dialog.table-export .export-summary code:has-text('export-table')")
    assert (
        "No filter of your own" in page.locator("dialog.table-export .export-summary").inner_text()
    )
    page.fill(
        "dialog.table-export input[aria-label='Export name']", f"tab_{browser.browser_type.name}"
    )
    page.locator("dialog.table-export input[value=parquet]").check()
    page.wait_for_selector(
        f"dialog.table-export .export-summary code:has-text('tab_{browser.browser_type.name}')"
    )
    page.wait_for_selector("dialog.table-export .export-summary code:has-text('-f parquet')")
    # (the screenshot comes last: it swaps real folders for $ELYNX_OUTPUT_DIR in the page's fields)
    page.click("dialog.table-export button:has-text('Export'):not(:has-text('table'))")
    page.wait_for_selector("dialog.confirm[open] .warn:has-text('No filter')")
    page.click("dialog.confirm button:has-text('Export')")
    page.wait_for_selector("dialog.table-export .export-summary :text('table.parquet')")
    assert page.locator("dialog.table-export progress").get_attribute("value") == "1"
    assert not page.errors, page.errors
    shot(page, "export_table", browser)


def test_new_column_types(page, server, browser):
    """#154 item 2: text columns are offered only as a in = and ≠."""
    page.goto(f"{server}/?token={TOKEN}")
    page.wait_for_selector("#explorer-plot .main-svg", timeout=20000)
    page.click("button:has-text('New column')")
    opt = "dialog.newcol select[aria-label='{}'] option[value=MODEL]"
    page.select_option("dialog.newcol select[aria-label='Operation']", "-")
    assert (
        page.locator(opt.format("a")).is_disabled() and page.locator(opt.format("b")).is_disabled()
    )
    page.select_option("dialog.newcol select[aria-label='Operation']", "==")
    assert (
        page.locator(opt.format("a")).is_enabled() and page.locator(opt.format("b")).is_disabled()
    )
    page.click("dialog.newcol button:has-text('Cancel')")
    assert not page.errors, page.errors


VIEWS_148 = [("T1", "elynx vs ELAsTiCC"), ("T2", "Feature leakage"), ("T3", "Per-class heatmap"),
             ("T3", "Precision vs recall"), ("T3", "Score vs window"), ("T3", "Seed spread"),
             ("T5nn", "Coverage"), ("T6", "Coverage"), ("T7", "Forecast error")]  # fmt: skip


def test_benchmark_views_148(page, server, browser):
    """#148 part 1: every new view draws a chart and a table, without errors."""
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Benchmarks')")
    page.select_option("select[aria-label='Benchmark folder']", label="views_bench")
    for test, tab in VIEWS_148:
        page.click(f"table.tests a:text-is('{test}')")
        page.click(f"[role=tab]:has-text('{tab}')")
        page.wait_for_selector(".tab-body .main-svg", timeout=20000)
        page.wait_for_selector(".tab-body .bench-table tbody tr")
        assert "No rows" not in page.locator(".tab-body p.status").inner_text(), (test, tab)
        if tab == "Per-class heatmap":
            shot(page, "bench_heatmap", browser)
    # the forecast view switches its x-axis between horizon and cut
    page.select_option("select[aria-label='x axis']", "cut")
    page.wait_for_selector(".tab-body .bench-table th:has-text('cut')")
    assert not page.errors, page.errors


VIEWS_148_2 = [
    ("T3", "Confusion matrix"), ("T3", "ROC curves"), ("T5", "Score vs redshift"),
    ("T9", "Unknown classes"), ("T9", "Confusion matrix"), ("T10", "Drop per family"),
]  # fmt: skip


def test_benchmark_views_148_part2(page, server, browser):
    """#148 part 2: the new views draw; a confusion cell lists its objects."""
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Benchmarks')")
    page.select_option("select[aria-label='Benchmark folder']", label="views_bench")
    for test, tab in VIEWS_148_2:
        page.click(f"table.tests a:text-is('{test}')")
        page.click(f"[role=tab]:has-text('{tab}')")
        page.wait_for_selector(".tab-body .main-svg", timeout=20000)
        page.wait_for_selector(".tab-body .bench-table tbody tr")
        assert "No " not in page.locator(".tab-body p.status").first.inner_text(), (test, tab)
        if (test, tab) == ("T9", "Unknown classes"):
            page.wait_for_selector("#bench-openset-classes .main-svg")
            shot(page, "bench_openset", browser)
        if (test, tab) == ("T9", "Confusion matrix"):  # T9 stores no objects: says so
            page.evaluate("document.getElementById('bench-confusion-plot')"
                          ".emit('plotly_click', {points: [{x: 'TDE', y: 'AGN'}]})")  # fmt: skip
            page.wait_for_selector(".bench-list p:has-text('only T3, T4 and T8')")
    # T3: click the cell "TDE put in KN"; its 5 objects are listed, most confident first
    page.click("table.tests a:text-is('T3')")
    page.click("[role=tab]:has-text('Confusion matrix')")
    page.wait_for_selector("#bench-confusion-plot .main-svg", timeout=20000)
    page.select_option("select[aria-label='model']", "rf")
    page.evaluate("document.getElementById('bench-confusion-plot')"
                  ".emit('plotly_click', {points: [{x: 'KN', y: 'TDE'}]})")  # fmt: skip
    page.wait_for_selector(".bench-list h3:has-text('TDE put in KN: 5 objects')")
    assert page.locator(".bench-list tbody tr").count() == 5
    assert page.locator(".bench-list button:has-text('Copy ID')").count() == 5  # not open here
    shot(page, "bench_confusion", browser)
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


def test_runs_page(page, server, browser):
    name = browser.browser_type.name
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Runs')")
    page.wait_for_selector(".runs-now tr[data-run]")
    assert page.locator(".dataset-select").is_hidden()
    # this browser's made-up generate run (serve_tiny.py), still going
    now = page.locator(f".runs-now tr[data-run]:has-text('FAKE_{name}')")
    assert "running" in now.inner_text()
    assert page.locator(".runs-history tr[data-run]").count() >= 1
    # one run: progress per class, resources, commands, the log
    now.click()
    page.wait_for_selector("table.classes td:has-text('SNIa')")
    page.wait_for_selector(".run-detail .chip:has-text('Memory')")
    page.wait_for_selector(".cmd pre:has-text('elynx runs cancel')")
    page.wait_for_function("document.querySelector('pre.log')?.textContent.includes('40/100')")
    assert "20%" in page.locator(".run-detail .progress").first.inner_text()  # (0 + 0.4) / 2
    shot(page, "runs_detail", browser)
    # the run is in the link
    url = page.url
    page.goto("about:blank")
    page.goto(url)
    page.wait_for_selector("table.classes td:has-text('SNIa')")
    # it ends: the page updates and shows a message
    (Path(os.environ["ELYNX_UI_TEST_FOLDER"]) / f"finish_{name}").touch()
    page.wait_for_selector("#toast:has-text('finished')", timeout=20000)
    page.wait_for_selector(".run-detail h2:has-text('finished')", timeout=20000)
    page.wait_for_function("document.querySelector('pre.log')?.textContent.includes('100/100')")
    # history: filter and open the benchmark results
    page.select_option("select[aria-label='Show']", "finished")
    page.fill("input[aria-label='Search runs']", "classify")
    page.wait_for_function("document.querySelectorAll('.runs-history tr[data-run]').length === 1")
    page.click(".runs-history tr[data-run]")
    page.click("button:has-text('Open results: T3')")
    page.wait_for_selector("h2:has-text('tiny_bench')")
    assert not page.errors, page.errors


def test_run_buttons(page, server, browser):
    """Cancel a running run with its button (after the confirmation); Resume asks first."""
    name = browser.browser_type.name
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Runs')")
    row = page.locator(f".runs-now tr[data-run]:has-text('FAKE_stop_{name}')")
    row.wait_for()
    row.click()
    page.click("button:has-text('Cancel now')")
    page.wait_for_selector("dialog.confirm[open] pre:has-text('generate')")
    page.click("dialog.confirm button:has-text('Go back')")  # nothing happens
    assert "running" in page.locator(".run-detail h2").inner_text()
    page.click("button:has-text('Cancel now')")
    page.click("dialog.confirm button:has-text('Cancel the run')")
    page.wait_for_selector(".run-detail h2:has-text('cancelled')", timeout=20000)
    # a cancelled generate run can be resumed; the dialog shows the command and the limits
    page.click("button:has-text('Resume')")
    page.wait_for_selector("dialog.confirm[open] pre:has-text('resume')")
    assert page.locator("dialog.confirm input[aria-label='Niceness']").input_value() == "10"
    page.click("dialog.confirm button:has-text('Go back')")
    assert not page.errors, page.errors


def test_builder_page(page, server, browser):
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('New run')")
    page.wait_for_selector("text=Common settings")
    assert page.locator(".dataset-select").is_hidden()
    # start from a shipped run file, change two settings
    page.select_option("select[aria-label='Start from']", label="configs/runs/test_100.yaml")
    page.click("button:has-text('Load')")
    page.wait_for_selector("text=Started from configs/runs/test_100.yaml")
    page.fill("#set-redshift-max", "0.5")
    page.locator("#set-redshift-max").dispatch_event("change")
    page.fill("#set-classes", "[TDE, SLSN-I]")
    page.locator("#set-classes").dispatch_event("change")
    page.wait_for_selector("pre.yaml:has-text('max: 0.5')", state="attached")
    page.wait_for_selector("table.facts td:has-text('200')")  # 2 classes x 100
    page.wait_for_selector("text=No mistakes found")
    # a typo is reported
    page.click("summary:has-text('All settings')")
    page.fill("#set-jobs", "eight")
    page.locator("#set-jobs").dispatch_event("change")
    page.wait_for_selector(".warn:has-text('jobs')")
    page.fill("#set-jobs", "")
    page.locator("#set-jobs").dispatch_event("change")
    page.wait_for_selector("text=No mistakes found")
    # save; saving again asks before replacing
    page.fill("input[aria-label='File name']", f"browser_{browser.browser_type.name}")
    page.click("button:has-text('Save run file')")
    page.wait_for_selector(f"text=browser_{browser.browser_type.name}.yaml")
    page.click("button:has-text('Save run file')")
    page.wait_for_selector("dialog.confirm[open]:has-text('Replace the file?')")
    page.click("dialog.confirm button:has-text('Go back')")
    shot(page, "builder", browser)
    # start: the saved file and an output folder are filled in; the confirmation shows the command
    assert page.locator("#opt-config").input_value().endswith(".yaml")
    assert (
        page.locator("#opt-output_dir")
        .input_value()
        .endswith(f"browser_{browser.browser_type.name}")
    )
    page.click("button:has-text('Check and start')")
    page.wait_for_selector("dialog.confirm[open] pre:has-text('elynx runs start')")
    page.wait_for_selector("dialog.confirm[open] th:has-text('Disk')")
    shot(page, "builder_confirm", browser)
    page.click("dialog.confirm button:has-text('Go back')")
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


def _call(server, method, path, body, header):
    import json as _json

    req = urllib.request.Request(
        server + path, data=_json.dumps(body).encode(), method=method,
        headers={**header, "Content-Type": "application/json"},
    )  # fmt: skip
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_settings_and_assistants(page, server, browser):
    """Tick boxes on Settings; an assistant's view change can be undone; a refusal is shown."""
    import urllib.error  # noqa: F401  (used by _call)

    user = {"x-elynx-token": TOKEN}
    agent = {"x-elynx-agent-token": "agenttest"}
    off = {k: False for k in ("enabled", "latex_exports", "start_dataset_runs")}
    assert _call(server, "PUT", "/api/settings/agents", {"values": off}, user) == 200
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Settings')")
    page.wait_for_selector("text=How strong this is")
    assert page.locator("#perm-latex_exports").is_disabled()  # main box off
    page.click("#perm-enabled")
    page.click("dialog.confirm button:has-text('Allow')")
    page.wait_for_selector("#perm-latex_exports:not([disabled])")
    page.click("#perm-latex_exports")
    page.wait_for_selector("#perm-latex_exports:checked")
    # an assistant can't change the boxes
    assert _call(server, "PUT", "/api/settings/agents", {"values": off}, agent) == 403
    # an assistant shows the Runs page; Undo brings Settings back
    view = {"view": {"page": "runs"}, "note": "the run you asked about"}
    assert _call(server, "PUT", "/api/view", view, agent) == 200
    page.wait_for_selector("#agent-bar:has-text('Changed by an assistant')", timeout=10000)
    page.wait_for_selector("nav a[aria-current='page']:has-text('Runs')")
    page.click("#agent-bar button:has-text('Undo')")
    page.wait_for_selector("nav a[aria-current='page']:has-text('Settings')")
    # starting a dataset run isn't ticked: refused, and the page says which box
    start = {"command": "generate", "values": {}, "confirmed": True}
    assert _call(server, "POST", "/api/launch", start, agent) == 403
    page.wait_for_selector("#agent-bar:has-text('Start dataset runs')", timeout=10000)
    page.click("#agent-bar a:has-text('Open Settings')")
    page.wait_for_selector("#agent-log td:has-text('refused')")
    shot(page, "settings", browser)
    assert not page.errors, page.errors


def test_export_for_a_paper(page, server, browser):
    """Datasets page: Export for a paper shows the files, writes them and checks they compile."""
    name = browser.browser_type.name
    page.goto(f"{server}/?token={TOKEN}")
    page.click("nav a:has-text('Datasets')")
    page.click("button:has-text('Export for a paper')")
    page.wait_for_selector("dialog.export[open] code:has-text('classes.tex')", timeout=30000)
    page.select_option("dialog.export select[aria-label='Journal style']", "plain")
    page.wait_for_selector("dialog.export summary:has-text('classes.tex')")
    page.fill("dialog.export input[aria-label='Export name']", f"tables_{name}")
    shot(page, "export", browser)
    page.click("dialog.export button:has-text('Write files')")
    page.wait_for_selector("dialog.export .export-result:has-text('preview.tex compiles')",
                           timeout=120000)  # fmt: skip
    assert page.locator("dialog.export a:has-text('Download zip')").count() == 1
    assert not page.errors, page.errors


def test_truth_toggle(page, server, browser):
    """The noiseless truth can be shown, faded or hidden, and the choice is kept in the view."""
    page.goto(f"{server}/?token={TOKEN}")
    page.wait_for_selector("#explorer-plot .main-svg", timeout=20000)
    page.evaluate("import('/static/app.js').then(m => m.openObject('1'))")
    page.wait_for_selector("#object-panel [aria-label='Noiseless truth']")
    page.wait_for_function("document.querySelectorAll('#object-panel .main-svg').length >= 1")

    def truth_traces():
        return page.evaluate(
            "[...document.querySelectorAll('#object-panel .plot.small')].flatMap(d => "
            "(d.data || []).filter(t => t.meta === 'truth').map(t => [t.opacity, t.visible]))"
        )

    assert truth_traces() and all(t == [1, True] for t in truth_traces())
    page.locator("#object-panel input[value=faded]").first.check()
    page.wait_for_function(
        "[...document.querySelectorAll('#object-panel .plot.small')].some(d => "
        "(d.data || []).some(t => t.meta === 'truth' && t.opacity < 1))"
    )
    assert all(t == [0.25, True] for t in truth_traces())
    page.locator("#object-panel input[value=hidden]").first.check()
    page.wait_for_function(
        "[...document.querySelectorAll('#object-panel .plot.small')].every(d => "
        "(d.data || []).filter(t => t.meta === 'truth').every(t => t.visible === false))"
    )
    assert "%22display%22%3A%7B%22truth%22%3A%22hidden%22" in page.url
    assert not page.errors, page.errors


def test_image_scales(page, server):
    """DS9-like limits and scales map values to 0..1 as expected."""
    page.goto(f"{server}/?token={TOKEN}")
    r = page.evaluate(
        """import('/static/imagescale.js').then(m => {
          const v = Array.from({length: 1001}, (_, i) => i / 10);   // 0..100
          const out = {};
          out.minmax = m.limits(v, 'minmax');
          out.p90 = m.limits(v, '90');
          out.user = m.limits(v, 'user', {min: 10, max: 20});
          out.z = m.limits(v, 'zscale');
          for (const s of Object.keys(m.SCALES)) {
            const t = m.stretch([0, 25, 50, 100], s, [0, 100]);
            out[s] = t;
          }
          out.cmapEnds = [m.colormap('grey', 0), m.colormap('grey', 1),
                          m.colormap('grey', 0, true)];
          out.withNull = m.stretch([null, NaN, 50], 'linear', [0, 100]);
          return out;
        })"""
    )
    assert r["minmax"] == [0, 100] and r["user"] == [10, 20]
    assert abs(r["p90"][0] - 5) < 0.2 and abs(r["p90"][1] - 95) < 0.2
    assert r["z"][0] >= 0 and r["z"][1] <= 100 and r["z"][0] < r["z"][1]
    for s in ("linear", "log", "pow", "sqrt", "squared", "asinh", "sinh", "histeq"):
        t = r[s]
        assert t[-1] == 1 and all(0 <= x <= 1 for x in t), s
        assert t == sorted(t), s  # every scale keeps the order of values
    assert r["linear"][0] == 0 and r["sqrt"][1] == 0.5 and r["squared"][2] == 0.25
    assert r["log"][1] > 0.25 > r["pow"][1]  # log brightens faint values, power darkens them
    assert r["cmapEnds"] == [[0, 0, 0], [255, 255, 255], [255, 255, 255]]
    assert r["withNull"][2] == 0.5
