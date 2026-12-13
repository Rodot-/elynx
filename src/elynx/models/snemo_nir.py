"""SNEMO joined to SALT3-NIR outside SNEMO's wavelength range (``extend: salt3-nir``).

SNEMO (Saunders et al. 2018) covers 3305-8586 A in the rest frame. Outside that range this source
uses the SALT3-NIR spectrum (x1 = 0, c = 0; Pierel et al. 2022), scaled at every phase so that it
meets SNEMO at the edge: the scale is the ratio of the two spectra over the 100 A next to each
edge. Inside the range the flux is SNEMO's, unchanged. Used by class SNIa-SNEMO.
"""

from __future__ import annotations

import numpy as np
import sncosmo

EDGE_WIDTH = 100.0  # [A] matching window at each edge


class SNEMONIRSource(sncosmo.Source):
    """SNEMO inside 3305-8586 A, SALT3-NIR scaled to meet it outside (2000-20000 A in all).

    Parameters
    ----------
    snemo : str
        SNEMO source name (snemo2, snemo7 or snemo15).
    nir : str
        Source used outside SNEMO's range (default ``salt3-nir``).
    """

    _param_names: list[str]
    param_names_latex: list[str]

    def __init__(self, snemo: str = "snemo7", nir: str = "salt3-nir"):
        self.name = f"{snemo}+{nir}"
        self.version = None
        self._snemo = sncosmo.get_source(snemo)
        self._nir = sncosmo.get_source(nir)
        self._nir.set(x0=1.0, x1=0.0, c=0.0)
        self._param_names = list(self._snemo.param_names)
        self.param_names_latex = list(self._snemo.param_names)
        self._parameters = np.array(self._snemo.parameters, dtype=float)
        self._phase = self._snemo._phase
        self._wave = np.concatenate(
            [
                self._nir._wave[self._nir._wave < self._snemo.minwave()],
                self._snemo._wave,
                self._nir._wave[self._nir._wave > self._snemo.maxwave()],
            ]
        )
        lo, hi = self._snemo.minwave(), self._snemo.maxwave()
        self._edges = (
            np.linspace(lo, lo + EDGE_WIDTH, 11),
            np.linspace(hi - EDGE_WIDTH, hi, 11),
        )

    def _flux(self, phase, wave):
        self._snemo._parameters = self._parameters
        phase, wave = np.atleast_1d(phase), np.atleast_1d(wave)
        lo, hi = self._snemo.minwave(), self._snemo.maxwave()
        inside = (wave >= lo) & (wave <= hi)
        out = np.zeros((len(phase), len(wave)))
        if inside.any():
            out[:, inside] = self._snemo._flux(phase, wave[inside])
        blue, red = wave < lo, wave > hi
        if blue.any() or red.any():
            # SALT3-NIR has no flux outside its own phase range: use its nearest phase
            ph_nir = np.clip(phase, self._nir.minphase(), self._nir.maxphase())
            for mask, edge in ((blue, self._edges[0]), (red, self._edges[1])):
                if not mask.any():
                    continue
                s_edge = self._snemo._flux(phase, edge).mean(axis=1)
                n_edge = self._nir._flux(ph_nir, edge).mean(axis=1)
                ratio = np.where(n_edge > 0, s_edge / np.where(n_edge > 0, n_edge, 1.0), 0.0)
                ratio = np.clip(ratio, 0.0, None)
                out[:, mask] = self._nir._flux(ph_nir, wave[mask]) * ratio[:, None]
        return out
