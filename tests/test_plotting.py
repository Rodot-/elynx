"""Importing elynx.plotting leaves matplotlib's backend alone (plots still show in notebooks)."""

import subprocess
import sys


def test_import_keeps_the_backend():
    code = (
        "import matplotlib; matplotlib.use('svg'); import elynx.plotting; "
        "assert matplotlib.get_backend() == 'svg', matplotlib.get_backend()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
