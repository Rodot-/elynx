"""A made-up ``generate`` run for the browser tests: it records progress and a log, then waits.

Usage: python fake_run.py FOLDER NAME   (it finishes when FOLDER/finish_NAME appears)
"""

import logging
import sys
import time
from pathlib import Path

from elynx import runs

folder, name = Path(sys.argv[1]), sys.argv[2]
logging.getLogger().setLevel(logging.INFO)
log = logging.getLogger("elynx")
with runs.track(["generate", "-o", str(folder / f"FAKE_{name}")]):
    runs.event(
        "class_start", cls="SNIa", target=100, index=1, total=2, message="[SNIa] started (1/2)"
    )
    log.info("[SNIa] z range [0.010, 1.200], N = 100")
    runs.event("progress", cls="SNIa", accepted=40, target=100, message="[SNIa] 40/100")
    log.info("  [SNIa] accepted 40/100 after 400 simulated")
    while not (folder / f"finish_{name}").exists():
        time.sleep(0.2)
    log.info("  [SNIa] accepted 100/100 after 1000 simulated")
    runs.event("class_done", cls="SNIa", written=100, simulated=1000, message="[SNIa] done")
