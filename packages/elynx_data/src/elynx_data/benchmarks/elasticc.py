"""Turn ELAsTiCC's training set (SNANA FITS in a tarball) into elynx's Parquet layout.

The result is a dataset folder that :class:`elynx_data.Catalog` opens like any elynx dataset::

    <out>/A_DATASET.json                                   {"genversion": "ELASTICC_TRAIN", ...}
    <out>/ELASTICC_TRAIN_<class>/parquet/<stem>_HEAD.parquet
    <out>/ELASTICC_TRAIN_<class>/parquet/<stem>_PHOT.parquet

ELAsTiCC's SNIDs are unique only within a class (1,383 appear in two classes), so each object's
``SNID`` becomes ``<class>:<SNID>`` (for example ``TDE:68445492``) and the original is kept in
``SNID_ELASTICC``. Files are read straight from the tarball (no unpacked FITS are kept). PHOT rows
get the object's ``SNID`` and ``SURVEY = "LSST"``; band ``Y`` becomes ``y`` as in elynx; the
separator rows between objects are dropped. Each chunk is written to a temporary name and renamed
when complete, so an interrupted run can be resumed: finished chunks are skipped.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GENVERSION = "ELASTICC_TRAIN"
#: PHOT columns kept (the others are constant or unused there)
PHOT_KEEP = [
    "MJD", "BAND", "PHOTFLAG", "FLUXCAL", "FLUXCALERR",
    "SIM_MAGOBS", "PSF_SIG1", "SKY_SIG", "ZEROPT",
]  # fmt: skip


def _read_fits(raw: bytes) -> pd.DataFrame:
    from astropy.table import Table

    if raw[:2] == b"\x1f\x8b":  # gzip
        raw = gzip.decompress(raw)
    df = Table.read(io.BytesIO(raw), hdu=1, format="fits").to_pandas()
    for c in df.columns:
        if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], bytes):
            df[c] = df[c].str.decode("utf-8").str.strip()
    return df


def convert_chunk(
    head: pd.DataFrame, phot: pd.DataFrame, cls: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert one SNANA HEAD/PHOT pair to elynx's tables.

    Parameters
    ----------
    head, phot : DataFrame
        The decoded FITS tables. ``PTROBS_MIN``/``PTROBS_MAX`` (1-based, inclusive) point into
        ``phot``.
    cls : str
        The ELAsTiCC class, used to make SNIDs unique (``<cls>:<SNID>``).

    Returns
    -------
    head, phot : DataFrame
        ``head`` with ``SNID`` = ``<cls>:<SNID>`` and the original in ``SNID_ELASTICC``;
        ``phot`` with the columns in :data:`PHOT_KEEP` plus ``SURVEY`` and ``SNID``, without
        separator rows, in HEAD order.
    """
    head = head.copy()
    orig = head["SNID"].astype(str).str.strip()
    head["SNID"] = cls + ":" + orig
    head.insert(1, "SNID_ELASTICC", orig)
    lo = head["PTROBS_MIN"].to_numpy(int) - 1
    hi = head["PTROBS_MAX"].to_numpy(int)
    n = hi - lo
    idx: np.ndarray = (
        np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)])
        if len(head)
        else np.array([], dtype=int)
    )
    cols = [c for c in PHOT_KEEP if c in phot.columns]
    out = phot.iloc[idx][cols].reset_index(drop=True)
    out["BAND"] = out["BAND"].astype(str).str.strip().replace({"Y": "y"})
    out.insert(2, "SURVEY", "LSST")
    out["SNID"] = np.repeat(head["SNID"].to_numpy(), n)
    # pointers into the new PHOT table (no separator rows), as elynx writes them
    end = np.cumsum(n)
    head["PTROBS_MIN"] = end - n + 1
    head["PTROBS_MAX"] = end
    return head, out


def class_names(tar_path: str | Path) -> list[str]:
    """ELAsTiCC class names in the tarball (folder ``ELASTICC_TRAIN_<class>``).

    Parameters
    ----------
    tar_path : str or Path

    Returns
    -------
    list of str
    """
    with tarfile.open(tar_path) as tar:
        tops = {m.split("/")[0] for m in tar.getnames()}
    pre = GENVERSION + "_"
    return sorted(t[len(pre) :] for t in tops if t.startswith(pre))


def convert(
    tar_path: str | Path,
    out: str | Path,
    classes: list[str] | None = None,
    max_chunks: int | None = None,
) -> dict:
    """Convert ELAsTiCC's training tarball to elynx's Parquet layout (resumable).

    Parameters
    ----------
    tar_path : str or Path
        ``FULL_ELASTICC_TRAIN.tar``.
    out : str or Path
        Output dataset folder (created).
    classes : list of str, optional
        ELAsTiCC class names to convert (default: all).
    max_chunks : int, optional
        Convert at most this many chunks per class (for tests).

    Returns
    -------
    dict
        ``{class: {"objects": n, "points": n, "chunks": n}}`` for the chunks written in this call.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "A_DATASET.json"
    if not meta.exists():
        meta.write_text(
            json.dumps(
                {"genversion": GENVERSION, "source": Path(tar_path).name,
                 "converted": time.strftime("%Y-%m-%dT%H:%M:%S"), "converter": __name__},
                indent=1,
            )
        )  # fmt: skip
    want = set(classes) if classes else None
    done: dict[str, dict] = {}
    # A tar file is read in order; members are paired by name, so HEAD and PHOT of a chunk are
    # held until both have been seen.
    pending: dict[str, dict[str, bytes]] = {}
    counts: dict[str, int] = {}
    with tarfile.open(tar_path) as tar:
        for m in tar:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) != 2 or not parts[1].endswith((".FITS.gz", ".FITS")):
                continue
            folder, fname = parts
            cls = folder[len(GENVERSION) + 1 :]
            if want is not None and cls not in want:
                continue
            kind = "HEAD" if "_HEAD.FITS" in fname else "PHOT" if "_PHOT.FITS" in fname else None
            if kind is None:
                continue
            stem = fname.split(f"_{kind}.FITS")[0]
            pq_dir = out / folder / "parquet"
            if (pq_dir / f"{stem}_PHOT.parquet").exists():
                continue  # finished earlier
            if max_chunks is not None and counts.get(cls, 0) >= max_chunks:
                continue
            key = f"{folder}/{stem}"
            fobj = tar.extractfile(m)
            if fobj is None:
                continue
            pending.setdefault(key, {})[kind] = fobj.read()
            if len(pending[key]) < 2:
                continue
            raw = pending.pop(key)
            head, phot = convert_chunk(_read_fits(raw["HEAD"]), _read_fits(raw["PHOT"]), cls)
            pq_dir.mkdir(parents=True, exist_ok=True)
            for name, df in (
                ("HEAD", head),
                ("PHOT", phot),
            ):  # HEAD first: PHOT marks the chunk done
                tmp = pq_dir / f"{stem}_{name}.tmp.parquet"
                df.to_parquet(tmp, index=False)
                tmp.replace(pq_dir / f"{stem}_{name}.parquet")
            counts[cls] = counts.get(cls, 0) + 1
            d = done.setdefault(cls, {"objects": 0, "points": 0, "chunks": 0})
            d["objects"] += len(head)
            d["points"] += len(phot)
            d["chunks"] += 1
            logger.info("%s: %s (%d objects)", cls, stem, len(head))
    if pending and max_chunks is None:
        logger.warning(
            "%d chunks had only HEAD or only PHOT: %s", len(pending), sorted(pending)[:3]
        )
    return done
