# tests
Run `pytest` (fast tests with toy surveys/models, no downloads). `pytest -m slow` runs tests needing the downloaded data.
`test_redback.py` is skipped where redback is not installed.
`test_code_style.py` runs `ruff` and `mypy` (skipped where they are not installed) and checks that the
user-facing API has numpy-style docstrings and type hints.
`test_cards.py` checks the survey cards: their depth matches the survey schedule, and the ZTF card shipped with
`elynx_data` is up to date (if it fails, run `elynx survey-cards` and commit the new cards).
`test_madeup.py` checks made-up surveys: filter shapes, zero points and the depth formula (S/N = 5 at the depth),
schedules, tiers and coverage, no trigger unless asked, add-survey keeps old data, `make-surveys` is seeded and rejects
impossible surveys, and their cards pass `elynx_data`'s checks. Its slow tests check that made-up copies of DECam and
ZTF give exactly the built-in noise, and that LSST's telescope values give LSST's published depths.
`test_tutorials.py` (slow, about 6 minutes) runs the five tutorial notebooks of `docs/tutorials` in order, on copies
and in a temporary output folder. `test_plotting.py` checks that importing `elynx.plotting` leaves matplotlib's backend
alone.

`test_uncle_val.py` checks the optional uncle-val noise model: it's off by default, refused for surveys
other than LSST without a model of their own, makes errors grow for bright sources, and writes
`SIM_FLUXCALERR_UNCORR` for LSST only (the last two are slow: they use the OpSim schedule and the
downloaded model).
