"""How fast does a loader deliver batches? ``loader_speed(loader)`` runs it and counts.

Use this to choose settings (workers, in_memory, batch size) on a new machine before training.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch


def loader_speed(
    loader: Iterable[dict],
    n_batches: int | None = 200,
    device: str | torch.device | None = None,
    warmup: int = 5,
) -> dict:
    """Measure how fast a loader gives batches.

    Parameters
    ----------
    loader : Loader or iterable of batches
    n_batches : int or None, default 200
        Batches to time; None runs one whole epoch.
    device : str or torch.device, optional
        Also copy each batch there (e.g. "cuda"), as a training loop would.
    warmup : int, default 5
        Batches run first and not timed.

    Returns
    -------
    dict
        ``batches``, ``seconds``, ``batches_per_s``, ``objects_per_s``, ``points_per_s`` (points
        of all views together, for loaders with views) and ``padding_share``.
    """
    import torch

    it = iter(loader)
    for _ in range(warmup):  # starts the workers and fills the file cache
        next(it, None)
    n_b = n_obj = n_pts = n_pad = 0
    t0 = time.perf_counter()
    for b in it:
        if device is not None:
            from elynx_data.torch_data import to_device

            b = to_device(b, device)
        n_b += 1
        n_obj += len(b["index"])
        # points of the base and every view
        for part in ([b] if "length" in b else []) + list(b.get("views", [])):
            n_pts += int(part["length"].sum())
            n_pad += int(part["mask"].numel()) if "mask" in part else int(part["length"].sum())
        if n_batches is not None and n_b >= n_batches:
            break
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {
        "batches": n_b,
        "seconds": round(dt, 3),
        "batches_per_s": round(n_b / dt, 1),
        "objects_per_s": round(n_obj / dt),
        "points_per_s": round(n_pts / dt),
        "padding_share": round(1 - n_pts / max(n_pad, 1), 3),
    }
