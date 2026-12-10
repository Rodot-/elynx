# docs/

Sphinx (ReadTheDocs theme, MyST markdown) documentation for elynx.

Build: `sphinx-build -b html docs docs/_build/html` (with the project environment active), then open
`docs/_build/html/index.html`.
Published at http://jackobrien.info/elynx/ by `.github/workflows/docs.yml` on every push to `master`
(pull requests only build it, as a check). Docs tools: `requirements.txt`.
`tutorials/` holds the tutorial notebooks (see `tutorials/README.md`).  `.readthedocs.yaml` (repo root) allows hosting on ReadTheDocs.
