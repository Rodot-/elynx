"""elynx export-selection: steps in order, resume after a stop, and no silent overwrites."""

from pathlib import Path

import pytest
from test_subset import dataset  # noqa: F401  (a tiny dataset fixture)

from elynx import export_selection as xs


@pytest.fixture()
def fake_steps(monkeypatch):
    """Record the steps instead of running the real exporters; fail where asked."""
    calls: list[str] = []
    fail = {"at": None}

    def run(step, dataset, src, target, ids, log):
        calls.append(step)
        if step == fail["at"]:
            target.mkdir(parents=True)
            raise KeyboardInterrupt("stopped")
        target.mkdir(parents=True)
        (target / "done.txt").write_text(f"{step} from {src}")

    monkeypatch.setattr(xs, "_run_step", run)
    monkeypatch.setattr(xs, "available", lambda f: True)
    return calls, fail


def test_order_and_source(tmp_path, fake_steps):
    calls, _ = fake_steps
    out = tmp_path / "exp"
    r = xs.export_selection(tmp_path / "DS", out, ["seldon", "alerts"], ids=["1", "2"], log=print)
    assert calls == ["subset", "alerts", "seldon"]  # subset first, then the fixed format order
    assert (out / "ALERTS" / "done.txt").read_text().endswith(str(out / "SUBSET"))
    assert (out / "selection_ids.txt").read_text().split() == ["1", "2"]
    assert set(r["folders"]) == {"subset", "alerts", "seldon"}
    # without ids: no subset, formats from the dataset itself
    calls.clear()
    xs.export_selection(tmp_path / "DS", tmp_path / "all", ["alerts"], log=print)
    assert calls == ["alerts"]
    assert (tmp_path / "all" / "ALERTS" / "done.txt").read_text().endswith(str(tmp_path / "DS"))


def test_resume_skips_done_and_redoes_the_interrupted_step(tmp_path, fake_steps):
    calls, fail = fake_steps
    out = tmp_path / "exp"
    fail["at"] = "alerts"
    with pytest.raises(KeyboardInterrupt):
        xs.export_selection(tmp_path / "DS", out, ["alerts", "seldon"], ids=["1"], log=print)
    assert calls == ["subset", "alerts"]
    calls.clear()
    fail["at"] = None
    r = xs.export_selection(tmp_path / "DS", out, ["alerts", "seldon"], ids=["1"], log=print)
    assert calls == ["alerts", "seldon"] and r["skipped"] == ["subset"]


def test_existing_folders_need_overwrite(tmp_path, fake_steps):
    out = tmp_path / "exp"
    (out / "HATS").mkdir(parents=True)
    assert xs.existing(out, ["hats"]) == ["HATS"]
    with pytest.raises(FileExistsError, match="HATS"):
        xs.export_selection(tmp_path / "DS", out, ["hats"], log=print)
    xs.export_selection(tmp_path / "DS", out, ["hats"], overwrite=True, log=print)
    assert (out / "HATS" / "done.txt").exists()


def test_unknown_or_missing_format(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="unknown"):
        xs.export_selection(tmp_path / "DS", tmp_path / "x", ["nope"])
    monkeypatch.setattr(xs, "available", lambda f: False)
    with pytest.raises(ValueError, match="fastavro"):
        xs.export_selection(tmp_path / "DS", tmp_path / "x", ["alerts"])


def test_real_subset_step(dataset: Path, tmp_path: Path):  # noqa: F811
    """The subset step really runs (the format steps have their own tests)."""
    import pandas as pd

    heads = sorted(dataset.glob("*/parquet/*_HEAD.parquet"))
    ids = sorted(pd.read_parquet(heads[0]).SNID.astype(str))[:3]
    out = tmp_path / "exp"
    xs._run_step("subset", dataset, dataset, out / "SUBSET", ids, print)
    kept = {str(s) for f in (out / "SUBSET").glob("*/parquet/*_HEAD.parquet")
            for s in pd.read_parquet(f).SNID}  # fmt: skip
    assert kept == set(ids)
