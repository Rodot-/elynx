"""Host galaxies, Milky Way dust and photometric redshifts.

Host galaxies are drawn from the public COSMOS2020 Classic catalogue (fetched with
``scripts/fetch_cosmos2020_hosts.py``) in a narrow redshift window around the transient,
weighted by a class-dependent rate proxy (stellar mass and/or star-formation rate).
Host photo-z errors are taken from the LSST photo-z library of Graham et al. (2018)
(``LSST_photoz_G18.HOSTLIB``, PLAsTiCC Zenodo record), by applying the
``ZPHOT - ZTRUE`` offset and ``ZPHOTERR`` of a G18 galaxy at the same true redshift.
"""

from __future__ import annotations

import gzip
import logging
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

from elynx import DATA_DIR

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# COSMOS2020 column -> LSST band used for HOSTGAL_MAG_<band>
HOST_MAG_COLS = {
    "u": "cfht_u_mag_auto",
    "g": "hsc_g_mag_auto",
    "r": "hsc_r_mag_auto",
    "i": "hsc_i_mag_auto",
    "z": "hsc_z_mag_auto",
    "Y": "hsc_y_mag_auto",
}
COSMOS_PIXEL_SCALE = 0.15  # arcsec / pixel for FLUX_RADIUS


class HostLibrary:
    """Host galaxies from the COSMOS2020 catalogue, with photo-z errors from the G18 library.

    Parameters
    ----------
    cfg : dict
        The ``hosts`` section of the run configuration (``library``, ``photoz_library``, ...).
    cosmology : astropy.cosmology.FlatLambdaCDM
    """

    def __init__(self, cfg: dict, cosmology: FlatLambdaCDM):
        self.cfg = cfg
        self.cosmo = cosmology
        path = DATA_DIR / cfg.get("library", "hosts/cosmos2020_hostlib.parquet")
        df = pd.read_parquet(path)
        df = df[
            np.isfinite(df["lp_zpdf"])
            & np.isfinite(df["hsc_i_mag_auto"])
            & (df["flux_radius"] > 0)
        ]
        df = df.sort_values("lp_zpdf").reset_index(drop=True)
        self.df = df
        self.z = df["lp_zpdf"].to_numpy()
        mass = 10 ** df["lp_mass_med"].to_numpy()
        sfr = 10 ** np.nan_to_num(df["lp_sfr_med"].to_numpy(), nan=-3.0)
        self.mass, self.sfr = mass, sfr
        # photo-z library
        self.pz = self._load_g18(
            DATA_DIR / cfg.get("photoz_library", "hosts/LSST_photoz_G18.HOSTLIB.gz")
        )
        logger.info(
            f"Host library: {len(df)} COSMOS2020 galaxies, {len(self.pz)} G18 photo-z entries"
        )

    @staticmethod
    def _load_g18(path):
        if not path.exists():
            return None
        rows = []
        with gzip.open(path, "rt") as fh:
            for line in fh:
                if line.startswith("GAL:"):
                    t = line.split()
                    rows.append((float(t[2]), float(t[3]), float(t[4])))
        a = np.array(rows)
        a = a[np.argsort(a[:, 0])]
        return a  # ztrue, zphot, zphoterr

    def rate_weights(self, idx: np.ndarray, weighting: str) -> np.ndarray:
        """How likely each galaxy is to host the transient.

        Parameters
        ----------
        idx : numpy.ndarray
            Galaxy rows.
        weighting : {"mass", "sfr", "mass+sfr", "uniform"}
            Stellar mass, star-formation rate, or the Sullivan et al. (2006) A+B model for SNe Ia.
            Anything else gives equal weights.

        Returns
        -------
        numpy.ndarray
        """
        if weighting == "mass":
            return self.mass[idx]
        if weighting == "sfr":
            return self.sfr[idx]
        if weighting == "mass+sfr":  # Sullivan et al. 2006 A+B model for SNe Ia
            return 5.3e-14 * self.mass[idx] + 3.9e-4 * self.sfr[idx]
        return np.ones(len(idx))

    def draw(
        self,
        z: np.ndarray,
        ra: np.ndarray,
        dec: np.ndarray,
        rng: np.random.Generator,
        weighting: str = "mass",
    ) -> pd.DataFrame:
        """Draw one host per object.

        Parameters
        ----------
        z : numpy.ndarray
            Redshifts of the objects.
        ra, dec : numpy.ndarray
            Positions of the objects [deg].
        rng : numpy.random.Generator
        weighting : str, default "mass"
            See :meth:`rate_weights`.

        Returns
        -------
        pandas.DataFrame
            HOSTGAL_* columns and the transient's offset from the host.
        """
        n = len(z)
        dz0 = self.cfg.get("dz", 0.02)
        out = {
            k: np.full(n, -999.0)
            for k in ["HOSTGAL_RA", "HOSTGAL_DEC", "HOSTGAL_SNSEP", "HOSTGAL_DDLR"]
        }
        for b in HOST_MAG_COLS:
            out[f"HOSTGAL_MAG_{b}"] = np.full(n, -999.0)
            out[f"HOSTGAL_MAGERR_{b}"] = np.full(n, -999.0)
        out["HOSTGAL_OBJID"] = np.full(n, -999, dtype=np.int64)
        out["HOSTGAL_LOGMASS"] = np.full(n, -999.0)
        out["HOSTGAL_LOGSFR"] = np.full(n, -999.0)
        out["HOSTGAL_ZTRUE_LIB"] = np.full(n, -999.0)
        snra, sndec = np.array(ra, float), np.array(dec, float)
        dist_now = self.cosmo.luminosity_distance(np.clip(z, 1e-4, None)).value
        for i in range(n):
            dz = dz0 * (1 + z[i])
            lo, hi = np.searchsorted(self.z, [z[i] - dz, z[i] + dz])
            while hi - lo < 20 and dz < 1.0:
                dz *= 2
                lo, hi = np.searchsorted(self.z, [z[i] - dz, z[i] + dz])
            cand = np.arange(lo, hi)
            if len(cand) == 0:
                continue
            w = self.rate_weights(cand, weighting)
            k = rng.choice(cand, p=w / w.sum())
            row = self.df.iloc[k]
            zlib = max(self.z[k], 1e-4)
            # shift magnitudes to the transient's redshift (distance modulus only)
            dm = 5 * np.log10(dist_now[i] / self.cosmo.luminosity_distance(zlib).value)
            for b, col in HOST_MAG_COLS.items():
                m = row[col]
                if np.isfinite(m) and m > 0:
                    out[f"HOSTGAL_MAG_{b}"][i] = m + dm
                    out[f"HOSTGAL_MAGERR_{b}"][i] = 0.01 + 0.03 * 10 ** (0.4 * (m + dm - 25.0))
            # transient position: exponential disk with half-light radius r_e
            r_e = (
                row["flux_radius"]
                * COSMOS_PIXEL_SCALE
                * (
                    self.cosmo.angular_diameter_distance(zlib).value
                    / self.cosmo.angular_diameter_distance(max(z[i], 1e-4)).value
                )
            )
            h = r_e / 1.678
            r = rng.gamma(2.0, h)
            ang = rng.uniform(0, 2 * np.pi)
            # host centre = transient position minus the offset
            dra = r * np.cos(ang) / 3600.0 / np.cos(np.radians(sndec[i]))
            ddec = r * np.sin(ang) / 3600.0
            out["HOSTGAL_RA"][i] = (snra[i] - dra) % 360
            out["HOSTGAL_DEC"][i] = sndec[i] - ddec
            out["HOSTGAL_SNSEP"][i] = r
            out["HOSTGAL_DDLR"][i] = r / max(r_e, 1e-3)
            out["HOSTGAL_OBJID"][i] = int(row["id"])
            out["HOSTGAL_LOGMASS"][i] = row["lp_mass_med"]
            out["HOSTGAL_LOGSFR"][i] = row["lp_sfr_med"]
            out["HOSTGAL_ZTRUE_LIB"][i] = row["lp_zpdf"]
        out.update(self.photoz(z, rng))
        hostless = out["HOSTGAL_OBJID"] < 0
        for key in ("HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR"):
            out[key][hostless] = -9.0
        out["HOSTGAL_NMATCH"] = np.where(hostless, 0, 1)
        out["HOSTGAL_NMATCH2"] = np.where(hostless, 0, 1)
        return pd.DataFrame(out)

    def photoz(self, z: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Host photometric redshifts.

        Applies the ZPHOT - ZTRUE offset and the ZPHOTERR of a G18 galaxy at the same true
        redshift; without the G18 file, a Gaussian error of 0.03 (1 + z).

        Parameters
        ----------
        z : numpy.ndarray
            True redshifts.
        rng : numpy.random.Generator

        Returns
        -------
        dict of str to numpy.ndarray
            HOSTGAL_PHOTOZ and HOSTGAL_PHOTOZ_ERR.
        """
        n = len(z)
        if self.pz is None:
            err = 0.03 * (1 + z)
            return {"HOSTGAL_PHOTOZ": z + rng.normal(0, err), "HOSTGAL_PHOTOZ_ERR": err}
        zt = self.pz[:, 0]
        pz, perr = np.empty(n), np.empty(n)
        for i in range(n):
            j = np.searchsorted(zt, z[i])
            lo, hi = max(j - 25, 0), min(j + 25, len(zt))
            k = rng.integers(lo, hi)
            pz[i] = max(z[i] + (self.pz[k, 1] - self.pz[k, 0]) * (1 + z[i]) / (1 + zt[k]), 0.0)
            perr[i] = self.pz[k, 2] * (1 + z[i]) / (1 + zt[k])
        return {"HOSTGAL_PHOTOZ": pz, "HOSTGAL_PHOTOZ_ERR": perr}


class MWDust:
    """Milky Way E(B-V) from the SFD98 map via ``dustmaps`` (data in data/dustmaps).

    Parameters
    ----------
    cfg : dict
        The ``mw_dust`` section of the run configuration: ``enabled`` (default True) and
        ``sfd_scale`` (default 0.86, the Schlafly & Finkbeiner 2011 recalibration).
    """

    def __init__(self, cfg: dict):
        self.enabled = cfg.get("enabled", True)
        self.scale = cfg.get("sfd_scale", 0.86)  # Schlafly & Finkbeiner 2011 recalibration
        self._query: Callable | None = None
        if self.enabled:
            from dustmaps.config import config as dm_config

            dm_config["data_dir"] = str(DATA_DIR / "dustmaps")
            from dustmaps.sfd import SFDQuery

            self._query = SFDQuery()

    def ebv(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """E(B-V) at some sky positions.

        Parameters
        ----------
        ra, dec : array-like
            Degrees.

        Returns
        -------
        numpy.ndarray
            Zeros when dust is turned off.
        """
        if not self.enabled:
            return np.zeros(len(ra))
        from astropy.coordinates import SkyCoord

        c = SkyCoord(ra=np.asarray(ra) * 1.0, dec=np.asarray(dec) * 1.0, unit="deg", frame="icrs")
        return self.scale * np.asarray(cast("Callable", self._query)(c))


def fetch_sfd() -> None:
    """Download the SFD dust maps into data/dustmaps (one-time, ~130 MB)."""
    from dustmaps.config import config as dm_config

    dm_config["data_dir"] = str(DATA_DIR / "dustmaps")
    import dustmaps.sfd

    dustmaps.sfd.fetch()
