"""Progress of a benchmark run, for the run registry (``elynx runs``) and the dashboard.

When a benchmark runs under the ``elynx`` command line, each step (usually one seed of one
setting) is recorded as a ``step`` event in the run's record, so ``elynx runs show`` and the
dashboard's Runs page can show "step 5 of 24". Without ``elynx`` (for example in a notebook), this
does nothing.
"""

from __future__ import annotations

from typing import Any


def _event(kind: str, **data: Any) -> None:
    try:
        from elynx import runs
    except ImportError:  # elynx_data used on its own
        return
    runs.event(kind, **data)


class Steps:
    """Count the steps of one benchmark test.

    Parameters
    ----------
    test : str
        The test's name (``T3``...).
    total : int, optional
        How many steps there will be, when known.

    Examples
    --------
    >>> steps = Steps("T3", total=4)
    >>> for seed in range(4):
    ...     steps(f"seed {seed}")
    """

    def __init__(self, test: str, total: int | None = None) -> None:
        self.test = test
        self.total = total
        self.index = 0

    def __call__(self, label: str) -> None:
        """Record that a step starts.

        Parameters
        ----------
        label : str
            What the step is, for example ``"fine lc seed 1"``.
        """
        self.index += 1
        of = f"/{self.total}" if self.total else ""
        _event(
            "step",
            test=self.test,
            step=label,
            index=self.index,
            total=self.total,
            message=f"{self.test} step {self.index}{of}: {label}",
        )
