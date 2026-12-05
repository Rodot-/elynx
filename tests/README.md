# tests
Run `pytest` (fast tests with toy surveys/models, no downloads). `pytest -m slow` runs tests needing the downloaded data.
`test_redback.py` is skipped where redback is not installed.
`test_code_style.py` runs `ruff` and `mypy` (skipped where they are not installed) and checks that the
user-facing API has numpy-style docstrings and type hints.
`test_cards.py` checks the survey cards: their depth matches the survey schedule, and the ZTF card shipped with
`elynx_data` is up to date (if it fails, run `elynx survey-cards` and commit the new cards).
