"""The niceness setting (issue #48): data-making commands lower their CPU priority."""

import os
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from elynx.cli import app
from elynx.config import DEFAULT_NICENESS, apply_niceness, load_config

CHILD = """
import multiprocessing as mp, os, sys
from elynx.config import apply_niceness
v = None if sys.argv[1] == "none" else int(sys.argv[1])
apply_niceness(v)
with mp.get_context("spawn").Pool(1) as pool:
    print(os.nice(0), pool.apply(os.nice, (0,)))
"""


def _run(value: str) -> tuple[int, int]:
    # in a new process: niceness can't be lowered again once raised
    out = subprocess.run(
        [sys.executable, "-c", CHILD, value], capture_output=True, text=True, check=True
    )
    main, worker = out.stdout.split()
    return int(main), int(worker)


def test_default_setting_is_10() -> None:
    assert load_config()["niceness"] == 10 == DEFAULT_NICENESS


@pytest.mark.parametrize(("value", "want"), [("none", 10), ("15", 15)])
def test_niceness_is_raised_and_inherited_by_workers(value: str, want: int) -> None:
    base = os.nice(0)
    expect = max(base, want)
    assert _run(value) == (expect, expect)


def test_niceness_never_goes_down() -> None:
    base = os.nice(0)
    assert _run("0") == (base, base)


@pytest.mark.parametrize("bad", [-1, 20])
def test_niceness_outside_0_to_19_is_refused(bad: int) -> None:
    with pytest.raises(ValueError, match="between 0 and 19"):
        apply_niceness(bad)


@pytest.mark.parametrize(
    "command", ["generate", "yields", "add-survey", "add-host-images", "add-real-host-images"]
)
def test_data_commands_have_a_niceness_option(command: str) -> None:
    out = CliRunner().invoke(app, [command, "--help"], env={"COLUMNS": "200"})
    assert out.exit_code == 0
    assert "--niceness" in out.output
