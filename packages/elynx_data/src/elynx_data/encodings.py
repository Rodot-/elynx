"""Survey encodings for PyTorch: band descriptions from the survey cards, as model inputs.

A batch holds small band numbers (``batch["band"]``); the description of band k is row k of
the band table. A model looks the rows up (``table[batch["band"]]``), so a new survey only
needs a new card, not new learned IDs.

* ``band_table(loader_or_dataset)``: (values, present, names) as tensors.
  ``standardize=True`` rescales every non-curve feature to mean 0 and spread 1 over the bands
  (curves are already 0-1).
* ``rest_frame_curves(curves, grid, z)``: the response curves as seen from the object's rest
  frame (shifted to shorter wavelength by 1 + z). Only use this when the model may know the
  redshift (for example a photo-z input): with the true redshift it would reveal the target.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from elynx_data.store import PointStore
    from elynx_data.torch_data import LightCurveDataset, Loader


def _store(x) -> PointStore:
    if hasattr(x, "manifest") and hasattr(x, "objects"):
        return x
    while hasattr(x, "dataset") and not hasattr(x, "store"):
        x = x.dataset
    return x.store


def band_table(
    x: Loader | LightCurveDataset | PointStore,
    standardize: bool = True,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Facts about each band, as tensors.

    Parameters
    ----------
    x : Loader, LightCurveDataset or PointStore
    standardize : bool, default True
        Scale each feature to mean 0 and spread 1 over the bands.
    device : str or torch.device, optional

    Returns
    -------
    values : torch.Tensor
        [n_bands, n_features]; missing values are 0. ``values[batch["band"]]`` gives every
        point's band features.
    present : torch.Tensor
        bool, the same shape.
    names : list of str

    Raises
    ------
    ValueError
        If the export was made without band features.
    """
    from safetensors.numpy import load_file

    store = _store(x)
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


def curve_grid(x: Loader | LightCurveDataset | PointStore) -> np.ndarray:
    """Wavelengths of the curve features (``curve_0`` ...).

    Parameters
    ----------
    x : Loader, LightCurveDataset or PointStore

    Returns
    -------
    numpy.ndarray
        Angstrom.
    """
    store = _store(x)
    g = store.manifest["prepare"]["curve_grid"]
    return np.geomspace(g[0], g[1], int(g[2]))


def curve_columns(names: Sequence[str]) -> list[int]:
    """Positions of the curve features in a list of band-feature names.

    Parameters
    ----------
    names : list of str

    Returns
    -------
    list of int
    """
    return [k for k, n in enumerate(names) if n.startswith("curve_")]


def rest_frame_curves(
    curves: torch.Tensor, grid: np.ndarray | Sequence[float], z: torch.Tensor
) -> torch.Tensor:
    """Move filter curves to each object's rest frame.

    Rest-frame wavelength = observed / (1 + z), so value k becomes the observed curve at
    grid[k] * (1 + z) (linear interpolation in log wavelength; 0 beyond the grid).

    Parameters
    ----------
    curves : torch.Tensor
        [n_bands, G], on the log-spaced ``grid``.
    grid : array-like
        The G wavelengths [Angstrom].
    z : torch.Tensor
        [B] redshifts.

    Returns
    -------
    torch.Tensor
        [B, n_bands, G].
    """
    grid = np.asarray(grid, float)
    step = np.log(grid[1] / grid[0])
    g = curves.shape[-1]
    shift = torch.log1p(z.to(curves.dtype)) / step  # in grid cells, [B]
    # [B, G]
    pos = torch.arange(g, device=curves.device, dtype=curves.dtype)[None, :] + shift[:, None]
    lo = pos.floor().long()
    frac = (pos - lo.to(pos.dtype))[:, None, :]

    def at(i):
        ok = (i >= 0) & (i < g)
        v = curves[:, i.clamp(0, g - 1)].permute(1, 0, 2)  # [B, n_bands, G]
        return v * ok[:, None, :]

    return at(lo) * (1 - frac) + at(lo + 1) * frac
