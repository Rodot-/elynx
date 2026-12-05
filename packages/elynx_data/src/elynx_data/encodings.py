"""Survey encodings for PyTorch: band descriptions from the survey cards, ready to use as model inputs.

A batch holds small band numbers (``batch["band"]``); the description of band k is row k of the band table.
A model looks the rows up (``table[batch["band"]]``), so a new survey only needs a new card, not new learned IDs.

* ``band_table(loader_or_dataset)``: (values, present, names) as tensors. ``standardize=True`` rescales every
  non-curve feature to mean 0 and spread 1 over the bands (curves are already 0-1).
* ``rest_frame_curves(curves, grid, z)``: the response curves as seen from the object's rest frame (shifted to shorter
  wavelength by 1 + z). Only use this when the model may know the redshift (for example a photo-z input): with the
  true redshift it would reveal the target.
"""

from __future__ import annotations

import numpy as np
import torch


def _store(x):
    while hasattr(x, "dataset") and not hasattr(x, "store"):
        x = x.dataset
    return x.store


def band_table(x, standardize: bool = True, device=None):
    """(values [n_bands, n_features], present, names) for a loader, dataset or ``PointStore``.

    Missing values are 0 with present False. Raises if the export was made without band features."""
    from safetensors.numpy import load_file

    store = x if hasattr(x, "manifest") and hasattr(x, "objects") else _store(x)
    bi = store.manifest.get("band_features")
    if not bi:
        raise ValueError(
            "the export has no band features (export with Prepare(band_features=[...]))"
        )
    a = load_file(str(store.folder / bi["file"]))
    v, m, names = a["band_features"].astype(np.float32), a["band_features_mask"], list(bi["names"])
    if standardize:
        for k, n in enumerate(names):
            if n.startswith("curve_") or not m[:, k].any():
                continue
            col = v[m[:, k], k]
            sd = col.std()
            v[:, k] = np.where(m[:, k], (v[:, k] - col.mean()) / (sd if sd > 0 else 1.0), 0.0)
    return torch.from_numpy(v).to(device), torch.from_numpy(m).to(device), names


def curve_grid(x) -> np.ndarray:
    """Wavelengths [Angstrom] of the curve features (``curve_0`` ...)."""
    store = x if hasattr(x, "manifest") and hasattr(x, "objects") else _store(x)
    g = store.manifest["prepare"]["curve_grid"]
    return np.geomspace(g[0], g[1], int(g[2]))


def curve_columns(names) -> list[int]:
    return [k for k, n in enumerate(names) if n.startswith("curve_")]


def rest_frame_curves(curves: torch.Tensor, grid, z: torch.Tensor) -> torch.Tensor:
    """Curves [n_bands, G] on a log-spaced grid -> [B, n_bands, G] in each object's rest frame.

    Rest-frame wavelength = observed / (1 + z), so value k becomes the observed curve at grid[k] * (1 + z)
    (linear interpolation in log wavelength; 0 beyond the grid)."""
    grid = np.asarray(grid, float)
    step = np.log(grid[1] / grid[0])
    g = curves.shape[-1]
    shift = torch.log1p(z.to(curves.dtype)) / step  # in grid cells, [B]
    pos = (
        torch.arange(g, device=curves.device, dtype=curves.dtype)[None, :] + shift[:, None]
    )  # [B, G]
    lo = pos.floor().long()
    frac = (pos - lo.to(pos.dtype))[:, None, :]

    def at(i):
        ok = (i >= 0) & (i < g)
        v = curves[:, i.clamp(0, g - 1)].permute(1, 0, 2)  # [B, n_bands, G]
        return v * ok[:, None, :]

    return at(lo) * (1 - frac) + at(lo + 1) * frac
