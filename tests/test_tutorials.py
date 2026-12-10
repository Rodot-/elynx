"""The tutorial notebooks in docs/tutorials run from start to end (slow: about 7 minutes).

They are run on copies, in a temporary output folder, so the stored notebooks and your datasets
don't change.
"""

import shutil
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parents[1] / "docs" / "tutorials").glob("*.ipynb"))


@pytest.mark.slow
def test_tutorials_run_in_order(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    assert len(NOTEBOOKS) == 6
    monkeypatch.setenv("ELYNX_OUTPUT_DIR", str(tmp_path / "output"))  # the kernels inherit it
    work = tmp_path / "tutorials"
    work.mkdir()
    for path in NOTEBOOKS:  # in order: tutorial 1 makes the dataset the others use
        copy = work / path.name
        shutil.copy(path, copy)
        nb = nbformat.read(copy, as_version=4)
        client = nbclient.NotebookClient(
            nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(work)}}
        )
        client.execute()
        errors = [o for c in nb.cells for o in c.get("outputs", []) if o.output_type == "error"]
        assert not errors, (path.name, errors)
    assert (tmp_path / "output" / "ELYNX_TUTORIAL" / "A_CARDS").is_dir()
    assert (tmp_path / "output" / "ELYNX_TUTORIAL" / "HOSTIMG" / "objects.parquet").exists()


def test_stored_outputs_have_no_local_paths():
    # outputs are saved with the notebooks; folders on the machine that ran them stay private
    for path in NOTEBOOKS:
        text = path.read_text()
        for marker in ("/home/", "/media/", "/Users/", "C:\\\\Users"):
            assert marker not in text, (path.name, marker)
