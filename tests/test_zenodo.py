"""Zenodo packaging of a dataset (issue #39)."""

from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from elynx.cli import app
from elynx.sharing import verify_checksums
from elynx.zenodo import package_zenodo, plan_package


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ELYNX_T"
    for cls, n in (("SNIa", 5), ("KN_K17", 3)):
        d = root / f"ELYNX_T_{cls}"
        (d / "parquet").mkdir(parents=True)
        head = pd.DataFrame(
            {"SNID": [f"{cls}{i}" for i in range(n)], "NOBS_LSST": 1, "NOBS_MUA001": 2}
        )
        head.to_parquet(d / "parquet" / f"ELYNX_T_{cls}-0001_HEAD.parquet", index=False)
        pd.DataFrame({"SNID": head.SNID, "MJD": 1.0}).to_parquet(
            d / "parquet" / f"ELYNX_T_{cls}-0001_PHOT.parquet", index=False
        )
        (d / f"ELYNX_T_{cls}-0001_HEAD.FITS.gz").write_bytes(b"fits")
        (d / f"ELYNX_T_{cls}.README").write_text("readme")
    (root / "A_CARDS").mkdir()
    (root / "A_CARDS" / "MUA001.yaml").write_text("survey: MUA001\n")
    (root / "A_HISTORY.TXT").write_text("history\n")
    (root / "A_DATASET.json").write_text(
        json.dumps({"created_git": "abc1234", "elynx_version": "0.4.0"})
    )
    return root


def test_plan_leaves_out_fits(dataset: Path) -> None:
    groups = plan_package(dataset)
    assert set(groups) == {"", "ELYNX_T_SNIa", "ELYNX_T_KN_K17", "A_CARDS"}
    assert not any(r.name.endswith(".FITS.gz") for rs in groups.values() for r in rs)
    with_fits = plan_package(dataset, include_fits=True)
    assert any(r.name.endswith(".FITS.gz") for r in with_fits["ELYNX_T_SNIa"])


def test_package(dataset: Path, tmp_path: Path) -> None:
    before = sorted(p.relative_to(dataset) for p in dataset.rglob("*"))
    out = tmp_path / "zen"
    summary = package_zenodo(dataset, out, version="1.0")
    assert sorted(p.relative_to(dataset) for p in dataset.rglob("*")) == before
    assert summary["warnings"] == []
    names = {p.name for p in out.iterdir()}
    assert {
        "ELYNX_T_SNIa.tar",
        "A_CARDS.tar",
        "A_HISTORY.TXT",
        "README.md",
        ".zenodo.json",
        "A_FILES.json",
        "SHA256SUMS",
    } <= names
    assert len(names) == summary["n_files"]
    meta = json.loads((out / ".zenodo.json").read_text())
    assert meta["license"] == "cc-by-4.0" and meta["version"] == "1.0"
    assert "FILL IN" in meta["creators"][0]["name"]
    readme = (out / "README.md").read_text()
    assert "| SNIa | 5 |" in readme and "Made-up surveys: 1" in readme and "abc1234" in readme
    ok = subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=out, capture_output=True)
    assert ok.returncode == 0

    # unpack everything and check it against A_FILES.json
    copy = tmp_path / "unpacked" / "ELYNX_T"
    copy.mkdir(parents=True)
    for t in out.glob("*.tar"):
        with tarfile.open(t) as tf:
            tf.extractall(copy, filter="data")
    for name in ("A_HISTORY.TXT", "A_DATASET.json", "A_FILES.json"):
        (copy / name).write_bytes((out / name).read_bytes())
    assert verify_checksums(copy) == []
    with pytest.raises(FileExistsError):
        package_zenodo(dataset, out)


def test_size_warning(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import elynx.zenodo as z

    monkeypatch.setattr(z, "ZENODO_MAX_BYTES", 10)
    summary = package_zenodo(dataset, dataset.parent / "unused", dry_run=True)
    assert any("50 GB" in w for w in summary["warnings"])
    assert not (dataset.parent / "unused").exists()


def test_cli(dataset: Path, tmp_path: Path) -> None:
    r = CliRunner().invoke(app, ["package-zenodo", str(dataset), str(tmp_path / "z"), "--dry-run"])
    assert r.exit_code == 0 and "archives" in r.output
