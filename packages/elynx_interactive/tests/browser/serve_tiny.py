"""Serve the dashboard on a tiny made-up dataset and benchmark folder, for the browser tests.

Usage: python serve_tiny.py PORT TOKEN FOLDER   (FOLDER: where to write the tiny dataset)
"""

import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from conftest import write_bench, write_tiny  # noqa: E402
from elynx_interactive.server import create_app  # noqa: E402

port, token, folder = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
folder.mkdir(parents=True, exist_ok=True)
ds = folder / "TINY_DS"
if not ds.exists():
    write_tiny(folder)
bench = folder / "tiny_bench"
if not bench.exists():
    write_bench(folder)
app = create_app([ds], token=token, benchmarks=[bench])
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
