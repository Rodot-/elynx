"""Build the files for uploading a dataset to Zenodo by hand (issue #39).

``package_zenodo`` writes, in an output folder:

- one uncompressed ``.tar`` archive per class folder and per extra folder (host images,
  survey cards, made-up surveys); class archives hold Parquet only unless FITS is asked for;
- the small top-level files (history, format, model summary, class map) as they are;
- ``README.md``, describing the dataset and how to read it;
- ``.zenodo.json``, the record's metadata, with the authors left to fill in;
- ``A_FILES.json``, every packed dataset file with its size and SHA-256 checksum;
- ``SHA256SUMS`` for the files in the output folder itself.

Nothing is uploaded and the dataset folder is not changed.
"""

from __future__ import annotations

import json
import tarfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from elynx.sharing import SUMS_NAME, dataset_files, file_kind, sha256_file

ZENODO_MAX_BYTES = 50 * 10**9
ZENODO_MAX_FILES = 100
REPO_URL = "https://github.com/Rodot-/elynx"
DOCS_URL = "http://jackobrien.info/elynx/"
LICENSE = "cc-by-4.0"


def _is_fits(rel: Path) -> bool:
    return rel.name.endswith((".FITS.gz", ".FITS"))


def plan_package(root: Path, *, include_fits: bool = False) -> dict[str, list[Path]]:
    """Decide which dataset files go into which archive.

    Parameters
    ----------
    root : Path
        The dataset folder.
    include_fits : bool, optional
        Also pack the FITS copies of the object tables.

    Returns
    -------
    dict
        Archive name (without ``.tar``) to the files it holds, relative to ``root``. Loose
        top-level files are listed under ``""``.
    """
    groups: dict[str, list[Path]] = {}
    for rel in dataset_files(root):
        if _is_fits(rel) and not include_fits:
            continue
        key = "" if len(rel.parts) == 1 else rel.parts[0]
        groups.setdefault(key, []).append(rel)
    return groups


def _class_counts(root: Path) -> dict[str, int]:
    prefix = root.name + "_"
    counts: dict[str, int] = {}
    for f in sorted(root.glob(f"{prefix}*/parquet/*_HEAD.parquet")):
        cls = f.parts[-3][len(prefix) :]
        counts[cls] = counts.get(cls, 0) + pq.ParquetFile(f).metadata.num_rows
    return counts


def _surveys(root: Path) -> list[str]:
    head = next(root.glob(f"{root.name}_*/parquet/*_HEAD.parquet"), None)
    if head is None:
        return []
    return [c[5:] for c in pq.read_schema(head).names if c.startswith("NOBS_")]


def _readme(
    root: Path, counts: dict[str, int], surveys: list[str], info: dict[str, Any], fits: bool
) -> str:
    real = [s for s in surveys if not s.startswith("MU")]
    madeup = [s for s in surveys if s.startswith("MU")]
    lines = [
        f"# {root.name}",
        "",
        "Simulated light curves of astronomical transients, made with elynx "
        f"({REPO_URL}). Documentation: {DOCS_URL}",
        "",
        f"- Objects: {sum(counts.values())} in {len(counts)} classes",
        f"- Real surveys: {', '.join(real) or 'none'}",
    ]
    if madeup:
        lines.append(f"- Made-up surveys: {len(madeup)} ({madeup[0]} to {madeup[-1]})")
    if info.get("created_git"):
        lines.append(
            f"- Made with elynx {info.get('elynx_version', '?')}, commit {info['created_git']}"
        )
    lines += [
        f"- License: CC-BY-4.0 ({'Parquet and FITS' if fits else 'Parquet only'})",
        "",
        "## Classes",
        "",
        "| Class | Objects |",
        "|---|---|",
        *[f"| {c} | {n} |" for c, n in counts.items()],
        "",
        "## Files",
        "",
        "- `<DATASET>_<CLASS>.tar`: one class; unpack with `tar -xf`. Inside, `parquet/` holds",
        "  the HEAD (one row per object), PHOT (one row per observation) and TRUEGRID",
        "  (noiseless daily light curves) tables, in chunks of objects.",
        "- Other `.tar` files: host images (`HOSTIMG`), survey cards (`A_CARDS`) and made-up",
        "  survey settings (`A_SURVEYS`), when the dataset has them.",
        "- `A_FORMAT.TXT`: what every column means. `A_HISTORY.TXT`: how the dataset was made.",
        "- `A_RECIPE.yaml` (with `A_RECIPE_FILES.tar`): every step that made the dataset, with",
        "  the settings, code version and input checksums needed to make it again.",
        "- `A_FILES.json`: every packed file with its size and SHA-256 checksum.",
        "- `SHA256SUMS`: checksums of the files in this record; check with",
        "  `sha256sum -c SHA256SUMS`.",
        "",
        "After unpacking all archives into one folder, `elynx checksums <folder> --verify`",
        "checks every file.",
        "",
        "## Reading the data",
        "",
        "```python",
        "import glob",
        "import pandas as pd",
        f'folder = "{root.name}_<CLASS>/parquet"',
        "# one table per kind: the folder holds HEAD, PHOT and TRUEGRID files",
        "def read(kind):",
        '    files = sorted(glob.glob(f"{folder}/*_{kind}.parquet"))',
        "    return pd.concat(pd.read_parquet(f) for f in files)",
        "",
        'head, phot = read("HEAD"), read("PHOT")',
        "```",
        "",
        "For machine learning, the `elynx_data` package builds PyTorch loaders from these",
        f"files; see {DOCS_URL}.",
        "",
        "## Citing",
        "",
        f"Please cite this record and the works listed on the References page of {DOCS_URL}",
        "(the simulation tools, surveys and transient models the data were made with).",
        "",
    ]
    return "\n".join(lines)


def _zenodo_meta(
    root: Path, counts: dict[str, int], surveys: list[str], version: str | None
) -> dict[str, Any]:
    real = [s for s in surveys if not s.startswith("MU")]
    meta: dict[str, Any] = {
        "title": f"elynx simulated transient light curves: {root.name}",
        "upload_type": "dataset",
        "description": (
            f"<p>{sum(counts.values())} simulated light curves of astronomical transients in "
            f"{len(counts)} classes, observed by {', '.join(real)}"
            + (" and made-up surveys" if len(real) < len(surveys) else "")
            + f", made with <a href='{REPO_URL}'>elynx</a>. "
            f"See README.md and <a href='{DOCS_URL}'>the documentation</a>.</p>"
        ),
        "creators": [{"name": "FILL IN: Family name, Given names", "affiliation": "FILL IN"}],
        "license": LICENSE,
        "access_right": "open",
        "keywords": ["transients", "light curves", "simulation", "time-domain astronomy"],
        "related_identifiers": [
            {"identifier": REPO_URL, "relation": "isSupplementTo", "resource_type": "software"}
        ],
    }
    if version:
        meta["version"] = version
    return meta


def _tar(src_root: Path, rels: list[Path], dest: Path) -> None:
    tmp = dest.with_suffix(".tar.part")
    with tarfile.open(tmp, "w") as tf:
        for rel in rels:
            tf.add(src_root / rel, arcname=rel.as_posix(), recursive=False)
    tmp.rename(dest)


def package_zenodo(
    root: Path,
    out: Path,
    *,
    include_fits: bool = False,
    version: str | None = None,
    jobs: int = 2,
    dry_run: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build the files for a Zenodo record of a dataset, without uploading anything.

    Parameters
    ----------
    root : Path
        The dataset folder. It is only read.
    out : Path
        Output folder; must be empty or not exist.
    include_fits : bool, optional
        Also pack the FITS copies of the object tables (about twice the size).
    version : str, optional
        Version written to ``.zenodo.json``.
    jobs : int, optional
        Archives written at the same time.
    dry_run : bool, optional
        Only report what would be packed and its size.
    log : callable, optional
        Called with progress messages and warnings.

    Returns
    -------
    dict
        ``n_files`` (files in the record), ``total_bytes``, ``archives`` and ``warnings``.
    """
    root, out = Path(root), Path(out)
    say = log or (lambda _m: None)
    groups = plan_package(root, include_fits=include_fits)
    loose = groups.pop("", [])
    sizes = {k: sum((root / r).stat().st_size for r in v) for k, v in groups.items()}
    total = sum(sizes.values()) + sum((root / r).stat().st_size for r in loose)
    n_files = len(groups) + len(loose) + 4  # README, .zenodo.json, A_FILES.json, SHA256SUMS
    warnings: list[str] = []
    if total > ZENODO_MAX_BYTES:
        warnings.append(
            f"{total / 1e9:.1f} GB is over Zenodo's usual 50 GB per record: ask Zenodo "
            "for more space before uploading"
        )
    if n_files > ZENODO_MAX_FILES:
        warnings.append(f"{n_files} files is over Zenodo's usual 100 files per record")
    summary: dict[str, Any] = {
        "n_files": n_files,
        "total_bytes": total,
        "archives": {f"{k}.tar": sizes[k] for k in groups},
        "warnings": warnings,
    }
    say(f"{root.name}: {len(groups)} archives + {len(loose)} loose files, {total / 1e9:.2f} GB")
    for w in warnings:
        say(f"WARNING: {w}")
    if dry_run:
        return summary
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    def pack(key: str) -> None:
        _tar(root, groups[key], out / f"{key}.tar")
        say(f"  {key}.tar ({sizes[key] / 1e9:.2f} GB)")

    with ThreadPoolExecutor(max(1, jobs)) as pool:
        list(pool.map(pack, groups))
    for rel in loose:
        (out / rel.name).write_bytes((root / rel).read_bytes())

    every = [r for rs in groups.values() for r in rs] + loose
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        sums = list(pool.map(lambda r: sha256_file(root / r), every))
    inventory = {
        "dataset": root.name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "fits_included": include_fits,
        "n_files": len(every),
        "files": [
            {
                "path": r.as_posix(),
                "size": (root / r).stat().st_size,
                "sha256": s,
                "kind": file_kind(r),
                "archive": f"{r.parts[0]}.tar" if len(r.parts) > 1 else None,
            }
            for r, s in zip(every, sums, strict=True)
        ],
    }
    (out / "A_FILES.json").write_text(json.dumps(inventory, indent=1) + "\n")
    info_path = root / "A_DATASET.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    counts, surveys = _class_counts(root), _surveys(root)
    (out / "README.md").write_text(_readme(root, counts, surveys, info, include_fits))
    meta = _zenodo_meta(root, counts, surveys, version)
    (out / ".zenodo.json").write_text(json.dumps(meta, indent=1) + "\n")
    names = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != SUMS_NAME)
    (out / SUMS_NAME).write_text("".join(f"{sha256_file(out / n)}  {n}\n" for n in names))
    say(f"done: {out} (fill in the authors in .zenodo.json before uploading)")
    return summary
