"""Checksums and file list for sharing datasets (issue #39)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from elynx.cli import app
from elynx.sharing import (
    FILES_NAME,
    SUMS_NAME,
    file_kind,
    verify_checksums,
    write_checksums,
)


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ELYNX_T"
    for cls in ("SNIa", "KN_K17"):
        d = root / f"ELYNX_T_{cls}"
        (d / "parquet").mkdir(parents=True)
        for kind in ("HEAD", "PHOT"):
            (d / "parquet" / f"ELYNX_T_{cls}-0001_{kind}.parquet").write_bytes(
                f"{cls}{kind}".encode() * 100
            )
            (d / f"ELYNX_T_{cls}-0001_{kind}.FITS.gz").write_bytes(f"{kind}{cls}".encode())
    (root / "A_HISTORY.TXT").write_text("history\n")
    (root / "ELYNX_T_SNIa" / ".addsurvey_tmp").mkdir()
    (root / "ELYNX_T_SNIa" / ".addsurvey_tmp" / "piece.parquet").write_bytes(b"x")
    return root


def test_file_kind() -> None:
    assert file_kind(Path("A_X/parquet/A_X-0001_PHOT.parquet")) == "PHOT"
    assert file_kind(Path("A_X/A_X-0001_TRUEGRID.FITS.gz")) == "TRUEGRID"
    assert file_kind(Path("A_X/images/host_0001.npz")) == "images"
    assert file_kind(Path("A_HISTORY.TXT")) == "summary"


def test_write_and_verify(dataset: Path) -> None:
    info = write_checksums(dataset)
    assert info["n_files"] == 9  # 8 object files + history; hidden pieces left out
    entry = next(e for e in info["files"] if e["path"].endswith("SNIa-0001_PHOT.parquet"))
    assert entry["class"] == "SNIa" and entry["kind"] == "PHOT"
    data = (dataset / entry["path"]).read_bytes()
    assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert json.loads((dataset / FILES_NAME).read_text())["n_files"] == 9
    assert verify_checksums(dataset) == []


def test_sums_file_works_with_sha256sum(dataset: Path) -> None:
    write_checksums(dataset)
    out = subprocess.run(
        ["sha256sum", "--quiet", "-c", SUMS_NAME], cwd=dataset, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_verify_finds_problems(dataset: Path) -> None:
    write_checksums(dataset)
    phot = next(dataset.rglob("*SNIa-0001_PHOT.parquet"))
    phot.write_bytes(phot.read_bytes()[::-1])  # same size, different content
    next(dataset.rglob("*KN_K17-0001_HEAD.FITS.gz")).unlink()
    (dataset / "extra.txt").write_text("new")
    problems = verify_checksums(dataset)
    assert any(p.startswith("wrong checksum") for p in problems)
    assert any(p.startswith("missing") for p in problems)
    assert any(p == "not in the list: extra.txt" for p in problems)


def test_cli(dataset: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["checksums", str(dataset)]).exit_code == 0
    ok = runner.invoke(app, ["checksums", str(dataset), "--verify"])
    assert ok.exit_code == 0 and "all files match" in ok.output
    (dataset / "A_HISTORY.TXT").write_text("changed\n")
    bad = runner.invoke(app, ["checksums", str(dataset), "--verify"])
    assert bad.exit_code == 1
