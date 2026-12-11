"""Checksums and a file list for a finished dataset, so copies can be checked.

``write_checksums`` writes two files at the top of a dataset folder:

- ``SHA256SUMS``: one line per file, in the format ``sha256sum -c SHA256SUMS`` reads;
- ``A_FILES.json``: every file with its size, SHA-256 checksum, class and kind.

``verify_checksums`` checks a copy (for example a download) against ``A_FILES.json``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SUMS_NAME = "SHA256SUMS"
FILES_NAME = "A_FILES.json"
_SKIP_NAMES = {SUMS_NAME, FILES_NAME}
_KIND_RE = re.compile(r"_(HEAD|PHOT|TRUEGRID|SPEC)\.(FITS\.gz|FITS|parquet)$")


def file_kind(rel: Path) -> str:
    """Say what kind of file a dataset file is, from its name.

    Parameters
    ----------
    rel : Path
        Path of the file inside the dataset folder.

    Returns
    -------
    str
        ``HEAD``, ``PHOT``, ``TRUEGRID`` or ``SPEC`` for object tables, ``images`` for host
        images, ``cards`` for survey cards, ``summary`` for top-level text and JSON files,
        or ``other``.
    """
    m = _KIND_RE.search(rel.name)
    if m:
        return m.group(1)
    parts = {p.lower() for p in rel.parts[:-1]}
    if any("image" in p for p in parts):
        return "images"
    if "cards" in parts:
        return "cards"
    if len(rel.parts) == 1:
        return "summary"
    return "other"


def dataset_files(root: Path) -> Iterator[Path]:
    """List the files of a dataset, sorted, as paths relative to ``root``.

    Hidden files and folders (such as unfinished ``.addsurvey_tmp`` pieces), backups and
    the checksum files themselves are left out.

    Parameters
    ----------
    root : Path
        The dataset folder.

    Yields
    ------
    Path
        Each file's path relative to ``root``.
    """
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not p.is_file() or rel.name in _SKIP_NAMES:
            continue
        if any(part.startswith(".") for part in rel.parts) or ".before_" in rel.name:
            continue
        yield rel


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    """Return the SHA-256 checksum of a file, read in pieces.

    Parameters
    ----------
    path : Path
        The file.
    chunk : int, optional
        Bytes read at a time.

    Returns
    -------
    str
        The checksum as 64 hexadecimal characters.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _class_of(rel: Path, dataset: str) -> str | None:
    if len(rel.parts) < 2:
        return None
    top = rel.parts[0]
    prefix = dataset + "_"
    return top[len(prefix) :] if top.startswith(prefix) else None


def write_checksums(
    root: Path, *, jobs: int = 2, log: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Write ``SHA256SUMS`` and ``A_FILES.json`` for a dataset.

    Parameters
    ----------
    root : Path
        The dataset folder.
    jobs : int, optional
        Files checked at the same time.
    log : callable, optional
        Called with progress messages.

    Returns
    -------
    dict
        The contents written to ``A_FILES.json``.
    """
    root = Path(root)
    rels = list(dataset_files(root))
    if not rels:
        raise FileNotFoundError(f"no files found in {root}")
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        sums = list(pool.map(lambda r: sha256_file(root / r), rels))
    entries: list[dict[str, Any]] = [
        {
            "path": rel.as_posix(),
            "size": (root / rel).stat().st_size,
            "sha256": s,
            "kind": file_kind(rel),
            "class": _class_of(rel, root.name),
        }
        for rel, s in zip(rels, sums, strict=True)
    ]
    total = sum(int(e["size"]) for e in entries)
    info: dict[str, Any] = {
        "dataset": root.name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_files": len(entries),
        "total_bytes": total,
        "files": entries,
    }
    (root / FILES_NAME).write_text(json.dumps(info, indent=1) + "\n")
    (root / SUMS_NAME).write_text("".join(f"{e['sha256']}  {e['path']}\n" for e in entries))
    if log:
        log(f"{root.name}: {len(entries)} files, {total / 1e9:.2f} GB checked")
    return info


def verify_checksums(
    root: Path, *, jobs: int = 2, log: Callable[[str], None] | None = None
) -> list[str]:
    """Check a dataset folder against its ``A_FILES.json``.

    Parameters
    ----------
    root : Path
        The dataset folder.
    jobs : int, optional
        Files checked at the same time.
    log : callable, optional
        Called with one message per problem.

    Returns
    -------
    list of str
        Problems found: missing files, wrong sizes, wrong checksums and files not in the
        list. Empty when the copy is complete and unchanged.
    """
    root = Path(root)
    info = json.loads((root / FILES_NAME).read_text())
    listed = {e["path"]: e for e in info["files"]}
    problems: list[str] = []

    def check(e: dict[str, Any]) -> str | None:
        p = root / e["path"]
        if not p.is_file():
            return f"missing: {e['path']}"
        if p.stat().st_size != e["size"]:
            return f"wrong size: {e['path']}"
        if sha256_file(p) != e["sha256"]:
            return f"wrong checksum: {e['path']}"
        return None

    with ThreadPoolExecutor(max(1, jobs)) as pool:
        problems += [m for m in pool.map(check, listed.values()) if m]
    problems += [
        f"not in the list: {rel.as_posix()}"
        for rel in dataset_files(root)
        if rel.as_posix() not in listed
    ]
    if log:
        for m in problems:
            log(m)
    return problems
