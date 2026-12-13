# Contributing

Thank you for helping. There are two ways to contribute: telling us about a problem or an idea, and proposing a change
to the code or the docs. Both go through the project's [GitHub repository](https://github.com/Rodot-/elynx).

## Reporting bugs, limitations and ideas

Please [open an issue](https://github.com/Rodot-/elynx/issues/new/choose) for any of these. There is a form for each
kind, asking for the details below:

- **A bug:** something the code or a dataset does wrong. Say what you ran (the command or code, and the run file),
  what you expected, what happened (the error message or a plot), and which version (`elynx --version`, or the
  `ELYNXGIT` value stored in the dataset). If it affects a finished dataset, name the dataset and the class.
- **A limitation:** a simplification that matters for your work, such as a missing effect or a survey that isn't
  realistic enough. Say what you are trying to do and what would help. Known limitations are listed in
  {doc}`limitations` and known bugs in {doc}`known_bugs`, so check those first; a note that one of them matters to
  you is still useful.
- **A feature request:** a new class, survey, output or training option. Planned features, each with its issue, are on
  the {doc}`roadmap`; comment on the existing issue if your idea is already there.

One issue per topic makes it easier to follow up.

## Proposing a change

Every change goes through a pull request, and the maintainer reviews and merges it.

1. **Start from an issue.** Open one first, or comment on an existing one, so the plan can be agreed before much work
   is done.
2. **Make a branch** from `master` (in your fork, or in the repository if you have access). Never work on `master`
   itself.
3. **Open a draft pull request early**, with `Closes #N` for its issue. Describe the plan, and put any open
   questions in the description. Follow-up questions go in comments on the pull request.
4. **Don't rewrite history.** Don't force-push, and don't rebase or squash commits that are already pushed. Add new
   commits instead, so reviewers can follow what changed.
5. **Mark the pull request ready for review** when the work is done and every item in the checklist below holds.
   Before marking it ready, re-read every comment on the pull request and its issue, and check that each one has
   been answered or acted on.
6. **The maintainer merges it.** Please don't merge your own pull request.

Keep each pull request to one topic. A change that touches the same files as another open pull request is easier to
review after that one is merged.

## Checklist before review

**Tests.** Run the tests of both packages; they are run separately, because the two packages have test files with the
same names:

```bash
python -m pytest -q -m "not slow"                           # the simulator, from the top folder
(cd packages/elynx_data && python -m pytest -q -m "not slow")
```

Add tests for new behaviour. Tests marked `slow` need the downloaded input data or the finished datasets; run them
too when you change the simulation or how datasets are read.

**Results don't change by accident.** A change that isn't meant to change simulated values must leave them identical:
make a small seeded run (`elynx generate ... --seed 7`) before and after, and compare the tables. FITS headers store
when a file was made, so compare the values, not the files. A new option that changes the data is off by default, or
is recorded in the dataset's settings, so that existing datasets can still be rebuilt exactly from their stored
settings. Finished datasets are never changed in place; ELYNX_TRAIN_01 is frozen.

**Code style.** PEP 8 with lines of up to 99 characters, checked by `ruff format`, `ruff check` and `mypy` (see "Code
style" in {doc}`installation`). Functions, classes and methods that users call have numpy-style docstrings and type
hints. Write docstrings and docs in plain language.

**Docs.** Every change updates the docs in the same pull request:

- a line in `CHANGELOG.md` under "Unreleased";
- the pages the change affects (commands in {doc}`cli`, settings in {doc}`configuration`, new limitations or bugs in
  {doc}`limitations` and {doc}`known_bugs`, papers and data in {doc}`references`);
- the READMEs, if the change affects installation or the quick start;
- **for a new or changed class or model:** the reason for each setting as a comment next to it in
  `configs/classes/<NAME>.yaml`, and the class's subsection in {doc}`models/index` (what the model is, its choices
  and why, options, limits). `tests/test_model_docs.py` fails if a class has no subsection.

The docs must build without warnings:

```bash
python -m sphinx -E -W -b html docs docs/_build/html
```

The same build runs as a check on every pull request, and the site is published from `master` after a merge.

**Nothing private or large in git.** No local paths, passwords, tokens or e-mail addresses in code, docs or notebooks.
Input data and datasets stay out of the repository: add a download step to `scripts/download_data.sh` or
{doc}`data` instead.

**Dependencies.** New packages come from conda-forge where possible. Add them to `environment.yml` and to the
`pyproject.toml` of the package that needs them; optional features go in an optional extra (such as `[hats]`).

## License

elynx is released under the [MIT license](https://github.com/Rodot-/elynx/blob/master/LICENSE). By opening a pull
request you agree that your contribution is released under the same license.

## Long runs

Data-making commands run at a low CPU priority by default (`--niceness`, default 10), so they don't slow down other
work on a shared machine. Use `--jobs` to stay within the share of cores and memory you are allowed, and prefer
commands that can continue after an interruption (`--resume`, or `elynx add-survey`, which continues from its
unfinished pieces).
