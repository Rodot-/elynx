"""Serve the dashboard on a tiny made-up dataset, benchmark folder and run history, for the
browser tests.

Usage: python serve_tiny.py PORT TOKEN FOLDER   (FOLDER: where to write the tiny dataset)
"""

import subprocess
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from conftest import write_bench, write_tiny, write_view_bench  # noqa: E402
from elynx_interactive.server import create_app  # noqa: E402

port, token, folder = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
folder.mkdir(parents=True, exist_ok=True)
ds = folder / "TINY_DS"
if not ds.exists():
    write_tiny(folder)
bench = folder / "tiny_bench"
if not bench.exists():
    write_bench(folder)
views_bench = folder / "views_bench"
if not views_bench.exists():
    write_view_bench(folder)
# run history: a finished benchmark run with its results, and a generate run that is still going
from elynx import runs  # noqa: E402

if not runs.all_runs():
    with runs.track(["bench", "classify", "-o", str(bench)]):
        runs.step("fine lc seed 0", 1, 2)
        runs.step("fine lc seed 1", 2, 2)
        runs.event("results", folder=str(bench / "T3"), message="results written: T3")
# one per browser, since each browser's test watches its own run finish
fakes = [
    subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("fake_run.py")), str(folder), b]
    )
    for b in ("chromium", "firefox", "stop_chromium", "stop_firefox")
]  # stop_*: test_run_buttons cancels them with the Cancel button
app = create_app([ds], token=token, benchmarks=[bench, views_bench], agent_token="agenttest")
try:
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1)
finally:
    for f in fakes:
        f.terminate()
