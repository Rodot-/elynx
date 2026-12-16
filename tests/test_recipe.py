"""Dataset recipes (A_RECIPE.yaml)."""

from __future__ import annotations

import gzip
import io
import json
import tarfile

import pytest
import yaml

from elynx import recipe


def test_configs_archive_is_reproducible(tmp_path):
    (tmp_path / "classes").mkdir()
    (tmp_path / "classes" / "A.yaml").write_text("x: 1\n")
    (tmp_path / "default.yaml").write_text("seed: 3\n")
    a = recipe.configs_archive(tmp_path)
    assert a == recipe.configs_archive(tmp_path)
    with tarfile.open(fileobj=io.BytesIO(a), mode="r:gz") as tar:
        names = tar.getnames()
        assert names == ["configs/classes/A.yaml", "configs/default.yaml"]
        member = tar.extractfile("configs/classes/A.yaml")
        assert member is not None and member.read() == b"x: 1\n"


def test_data_manifest_hashes_skips_outputs_and_caches(tmp_path):
    (tmp_path / "hosts").mkdir()
    (tmp_path / "hosts" / "lib.parquet").write_bytes(b"abc")
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports" / "big.bin").write_bytes(b"skip me")
    msgs: list[str] = []
    m = recipe.data_manifest(tmp_path, log=msgs.append)
    rows = [r.split("\t") for r in m.strip().splitlines()]
    assert [r[0] for r in rows] == ["hosts/lib.parquet"]
    assert rows[0][1] == "3"
    assert rows[0][2] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert (tmp_path / recipe.CHECKSUM_CACHE).exists()
    # second pass: nothing new to hash, same answer
    msgs.clear()
    assert recipe.data_manifest(tmp_path, log=msgs.append) == m
    assert msgs == []
    # a changed file is hashed again
    (tmp_path / "hosts" / "lib.parquet").write_bytes(b"abcd")
    assert recipe.data_manifest(tmp_path, log=msgs.append) != m


def test_record_finish_show_and_copy(tmp_path, monkeypatch):
    ds = tmp_path / "DS"
    ds.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    (data / "f.txt").write_text("hello")
    monkeypatch.setattr(recipe, "DATA_DIR", data)
    n = recipe.record_step(ds, "generate", {"config": {"seed": 1}}, classes={"TDE": 10})
    assert n == 1
    recipe.finish_step(ds, n, {"TDE": 9})
    r = yaml.safe_load((ds / recipe.RECIPE).read_text())
    st = r["steps"][0]
    assert st["kind"] == "generate" and st["options"]["config"]["seed"] == 1
    assert st["classes"]["TDE"] == {"requested": 10, "made": 9}
    for key in ("configs", "packages", "data"):
        assert (ds / recipe.FILES / st["files"][key]).exists()
    listing = gzip.decompress((ds / recipe.FILES / st["files"]["data"]).read_bytes()).decode()
    assert listing.startswith("f.txt\t5\t")
    # the same configs and data are stored once
    recipe.record_done(ds, "add_survey", {"surveys": ["ztf"]})
    r = recipe.read_recipe(ds)
    assert [s["step"] for s in r["steps"]] == [1, 2]
    assert r["steps"][1]["files"]["configs"] == st["files"]["configs"]
    assert "2. add_survey" in recipe.show(ds)
    # a subset inherits the recipe
    out = tmp_path / "SUB"
    out.mkdir()
    recipe.copy_recipe(ds, out)
    assert recipe.read_recipe(out)["dataset"] == "SUB"
    assert len(recipe.read_recipe(out)["steps"]) == 2
    assert (out / recipe.FILES / st["files"]["configs"]).exists()


def test_reconstruct_from_dataset_json(tmp_path, monkeypatch):
    commit = recipe.code_state()["git"]
    if commit is None:
        pytest.skip("not a git checkout")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(recipe, "DATA_DIR", data)
    ds = tmp_path / "OLD"
    ds.mkdir()
    meta = {
        "config": {"seed": 5},
        "runs": [
            {"run_id": 1, "date": "2026-01-01T00:00:00", "mode": "create", "git": commit,
             "elynx_version": "0.1.0", "command": "elynx generate", "classes": ["TDE"],
             "class_sizes": {"TDE": 100}},
            {"run_id": 2, "date": "2026-01-03T00:00:00", "mode": "add_survey", "git": commit,
             "command": "elynx add-survey -s ztf"},
        ],
        "added_surveys": [{"label": "ZTF", "run_id": 2}],
        "host_images": [{"made": "2026-01-02T00:00:00", "seed": 1}],
    }  # fmt: skip
    (ds / "A_DATASET.json").write_text(json.dumps(meta))
    recipe.reconstruct(ds, log=lambda m: None)
    r = recipe.read_recipe(ds)
    assert r["reconstructed"] is True
    assert [s["kind"] for s in r["steps"]] == ["generate", "host_images", "add_survey"]
    first = r["steps"][0]
    assert first["options"]["config"] == {"seed": 5}
    assert first["code"]["elynx"] == "0.1.0" and "elynx_version" not in first["options"]
    assert (ds / recipe.FILES / first["files"]["configs"]).exists()
    assert r["steps"][2]["options"]["labels"] == ["ZTF"]
    with pytest.raises(FileExistsError):
        recipe.reconstruct(ds, log=lambda m: None)


@pytest.mark.slow  # a real run with the LSST schedule
def test_generate_writes_a_recipe(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "RC"
    cmd = [sys.executable, "-m", "elynx.cli", "generate", "-o", str(out), "--class", "CART",
           "--n", "3", "--seed", "1", "--jobs", "1", "--surveys", "rubin",
           "--format", "parquet"]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)
    r = recipe.read_recipe(out)
    assert len(r["steps"]) == 1
    st = r["steps"][0]
    assert st["kind"] == "generate" and st.get("finished")
    assert st["classes"]["CART"]["requested"] == 3
    assert st["classes"]["CART"]["made"] == 3
    assert st["options"]["config"]["seed"] == 1
    for key in ("configs", "packages", "data"):
        assert (out / recipe.FILES / st["files"][key]).exists()


def test_rebuild_plan_puts_source_steps_aside(tmp_path):
    from elynx.rebuild import plan

    steps = [{"step": 1, "kind": "generate"}, {"step": 2, "kind": "add_survey"},
             {"step": 3, "kind": "subset"}, {"step": 4, "kind": "add_survey"}]  # fmt: skip
    out = tmp_path / "NEW"
    folders = [f for _, f in plan(steps, out, None)]
    assert folders == [tmp_path / "NEW_SOURCE"] * 2 + [out, out]
    folders = [f for _, f in plan(steps, out, tmp_path / "OLD")]
    assert folders == [None, None, out, out]
    assert [f for _, f in plan(steps[:2], out, None)] == [out, out]


def test_rebuild_checks_data_and_refuses(tmp_path, monkeypatch):
    from elynx.rebuild import check_steps, rebuild

    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("one")
    monkeypatch.setattr(recipe, "DATA_DIR", data)
    ds = tmp_path / "DS"
    ds.mkdir()
    recipe.record_done(ds, "host_images", {"seed": 1})
    steps = recipe.read_recipe(ds)["steps"]
    assert check_steps(ds, steps)["data"] == []
    (data / "a.txt").write_text("two")
    assert check_steps(ds, steps)["data"] == ["step 1: a.txt has changed"]
    with pytest.raises(RuntimeError, match="allow-data-changes"):
        rebuild(ds, tmp_path / "NEW", log=lambda m: None)
    # a dry run with permission only checks and plans
    res = rebuild(ds, tmp_path / "NEW", allow_data_changes=True, dry_run=True, log=lambda m: None)
    assert res["steps"] == [] and not (tmp_path / "NEW").exists()
    with pytest.raises(FileExistsError):
        rebuild(ds, ds, log=lambda m: None)


@pytest.mark.slow  # two real runs with the LSST and ZTF schedules
def test_rebuild_reproduces_a_dataset(tmp_path):
    import glob
    import subprocess
    import sys

    import pandas as pd

    orig, copy = tmp_path / "ORIG", tmp_path / "COPY"
    base = [sys.executable, "-m", "elynx.cli"]
    subprocess.run(base + ["generate", "-o", str(orig), "--class", "CART", "--n", "3", "--seed",
                           "1", "--jobs", "1", "--surveys", "rubin", "--format", "parquet"],
                   check=True, capture_output=True)  # fmt: skip
    subprocess.run(base + ["add-survey", "-d", str(orig), "-s", "ztf", "--jobs", "1"],
                   check=True, capture_output=True)  # fmt: skip
    subprocess.run(base + ["rebuild", str(orig), "-o", str(copy)], check=True,
                   capture_output=True)  # fmt: skip

    def load(d, table):
        files = sorted(glob.glob(f"{d}/*/parquet/*_{table}.parquet"))
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    for table in ("HEAD", "PHOT"):
        a = load(orig, table).drop(columns=["SIM_RUN_ID"], errors="ignore")
        b = load(copy, table).drop(columns=["SIM_RUN_ID"], errors="ignore")
        pd.testing.assert_frame_equal(a, b)
    r = recipe.read_recipe(copy)
    assert r["rebuilt_from"]["dataset"] == "ORIG"
    assert [s["kind"] for s in r["steps"]] == ["generate", "add_survey"]
