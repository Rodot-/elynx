"""Host galaxies, Milky Way dust and photometric redshifts.

With ``hosts.class_models: true`` in the run file, each class's ``host_model`` section picks
hosts and places the transient as in SCOTCH (Lokken et al. 2023): powers of stellar mass,
cuts and tapers in specific star-formation rate (sSFR), a metallicity term (from the
Mannucci et al. 2010, 2011 relation), a link between SN Ia stretch and host mass, where in the
host the transient sits, and hostless events. See ``docs/hosts.md``.

Host galaxies are drawn from the public COSMOS2020 Classic catalogue (fetched with
``scripts/fetch_cosmos2020_hosts.py``; galaxies above z = 4.6 in a second file) in a narrow
redshift window around the transient, weighted by a class-dependent rate proxy (stellar mass
and/or star-formation rate). With ``hosts.nearby: nsa``, nearby galaxies from the NASA-Sloan
Atlas join them (:func:`read_library`, :meth:`HostLibrary.nearby_factor`; issue #67).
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
from numpy.typing import ArrayLike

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
# log10(HST FLUX_RADIUS) as a quadratic in log10(ground FLUX_RADIUS) [arcsec], fitted on the
# 65,154 COSMOS2020 galaxies matched (< 0.5") to the GalSim COSMOS 25.2 HST sample (2026-12-12);
# valid for ground sizes of about 0.15-5 arcsec (median HST/ground ratio 0.43)
HST_SIZE_COEF = (-0.5711, 0.9478, -0.3612)
SSFR_PASSIVE = -11.5  # log10(sSFR / yr^-1) between passive and active galaxies (Sullivan+06)


def mannucci_metallicity(logm: ArrayLike, logsfr: ArrayLike) -> np.ndarray:
    """Gas-phase metallicity 12 + log(O/H) from stellar mass and SFR.

    The fundamental metallicity relation of Mannucci et al. 2010 (their Eq. 2) for
    mu_0.32 = log M* - 0.32 log SFR >= 9.5, and 8.93 + 0.51 (mu_0.32 - 10) below it, as
    combined by Mannucci et al. 2011 (their Eq. 2).

    Parameters
    ----------
    logm : numpy.ndarray
        log10 stellar mass [Msun].
    logsfr : numpy.ndarray
        log10 star-formation rate [Msun / yr].

    Returns
    -------
    numpy.ndarray
    """
    m = np.asarray(logm, float) - 10.0
    sfr = np.asarray(logsfr, float)
    eq2 = 8.90 + 0.37 * m - 0.14 * sfr - 0.19 * m**2 + 0.12 * m * sfr - 0.054 * sfr**2
    mu = np.asarray(logm, float) - 0.32 * sfr
    low = 8.93 + 0.51 * (mu - 10.0)
    return np.where(mu >= 9.5, eq2, low)


def garn_best_attenuation(logm: ArrayLike) -> np.ndarray:
    """H-alpha dust attenuation [mag] against stellar mass (Garn & Best 2010, Eq. 8).

    Parameters
    ----------
    logm : numpy.ndarray
        log10 stellar mass [Msun]; clipped to 8.5-11.5, the range of their fit.

    Returns
    -------
    numpy.ndarray
    """
    x = np.clip(np.asarray(logm, float), 8.5, 11.5) - 10.0
    return 0.91 + 0.77 * x + 0.11 * x**2 - 0.09 * x**3


def hst_half_light_radius(r_ground: ArrayLike) -> np.ndarray:
    """Hubble (HST) half-light radius from COSMOS2020's ground-based one [arcsec].

    Ground-based sizes include the atmosphere's blur and are about twice the Hubble sizes;
    see ``HST_SIZE_COEF``.

    Parameters
    ----------
    r_ground : array-like
        Ground-based FLUX_RADIUS [arcsec]; clipped to 0.15-5 arcsec, the range of the fit.

    Returns
    -------
    numpy.ndarray
    """
    x = np.log10(np.clip(np.asarray(r_ground, float), 0.15, 5.0))
    return np.asarray(10 ** np.polyval(HST_SIZE_COEF, x))


def light_fraction_radius(frac: ArrayLike) -> np.ndarray:
    """Radius, in disk scale lengths, holding a fraction of an exponential disk's light.

    Inverts F(<x) = 1 - (1 + x) exp(-x).

    Parameters
    ----------
    frac : numpy.ndarray
        Fractions in [0, 1).

    Returns
    -------
    numpy.ndarray
    """
    from scipy.special import lambertw

    f = np.clip(np.asarray(frac, float), 0.0, 1.0 - 1e-12)
    x = np.real(-1.0 - lambertw(-(1.0 - f) / np.e, k=-1))
    return np.where(f > 0, np.nan_to_num(x, nan=0.0), 0.0)  # F = 0 sits on the branch point


PSB_MIN_LOGM = 9.5  # see post_starburst()


def post_starburst(
    uv: np.ndarray, vj: np.ndarray, logm: np.ndarray, min_logm: float = PSB_MIN_LOGM
) -> np.ndarray:
    """Flag post-starburst ("young quiescent") galaxies from rest-frame colours.

    The UVJ selection of Whitaker et al. (2012, Sect. 3): inside the quiescent box
    (U-V > 0.8 (V-J) + 0.7, U-V > 1.3, V-J < 1.5) and young (V-J < 0.9). Galaxies below
    ``min_logm`` are left out: in COSMOS2020 the selection there is dominated by faint dwarfs
    with noisy colours (40% of quiescent galaxies at z < 0.5 would be "post-starburst",
    against about 1% above 10^9.5 Msun, as Whitaker et al. find at z < 1).

    Parameters
    ----------
    uv, vj : numpy.ndarray
        Rest-frame U-V and V-J colours (AB); NaN gives False.
    logm : numpy.ndarray
        log10 stellar mass [Msun].
    min_logm : float
        Lowest mass that can be flagged.

    Returns
    -------
    numpy.ndarray of bool
    """
    with np.errstate(invalid="ignore"):
        quiescent = (uv > 0.8 * vj + 0.7) & (uv > 1.3) & (vj < 1.5)
        return quiescent & (vj < 0.9) & (logm >= min_logm)


def host_model_weights(
    logm: np.ndarray,
    logsfr: np.ndarray,
    metal: np.ndarray,
    hm: dict,
    base: np.ndarray,
    x1: float | None = None,
    psb: np.ndarray | None = None,
) -> np.ndarray:
    """Relative probability of each candidate galaxy hosting one transient (SCOTCH-style).

    Parameters
    ----------
    logm, logsfr, metal : numpy.ndarray
        log10 stellar mass [Msun], log10 SFR [Msun / yr] and 12 + log(O/H) of the candidates.
    hm : dict
        The class's ``host_model`` section. Keys (all optional):
        ``base`` ("mass", "sfr", "mass+sfr", "uniform"); ``mass_power`` (multiply by
        M^p); ``ssfr_cut`` (zero below this log sSFR); ``ssfr_taper`` ({threshold, side}:
        exp(-distance in log sSFR) on the "below" or "above" side); ``metallicity``
        ({center, width}: a Gaussian in 12 + log(O/H)); ``ssfr_peak`` ({center, width}: a
        Gaussian in log sSFR, e.g. to favour green-valley galaxies); ``psb_boost`` ({factor}:
        multiply post-starburst hosts, flagged by ``psb``, by this factor); ``preset`` ("slsn" or
        "tde"); ``x1_mass`` (the Vincenzi et al. 2021 stretch-mass link).  The ``grid`` key
        (hosts matched to GHOST, issue #67) is applied by :meth:`HostLibrary.draw`, not here.
    base : numpy.ndarray
        Weights from ``base`` (computed by the caller).
    x1 : float, optional
        The transient's SALT stretch, for ``x1_mass``.
    psb : numpy.ndarray of bool, optional
        Post-starburst flag of the candidates (see :func:`post_starburst`), for ``psb_boost``.

    Returns
    -------
    numpy.ndarray
    """
    w = np.array(base, float)
    xs = logsfr - logm
    if hm.get("mass_power") is not None:
        w = w * 10 ** (float(hm["mass_power"]) * (logm - 10.0))
    if hm.get("ssfr_cut") is not None:
        w = np.where(xs >= float(hm["ssfr_cut"]), w, 0.0)
    tp = hm.get("ssfr_taper")
    if tp:
        thr = float(tp.get("threshold", SSFR_PASSIVE))
        if tp.get("side", "below") == "below":  # suppress passive hosts (SN Iax)
            w = w * np.where(xs >= thr, 1.0, np.exp(np.minimum(xs - thr, 0.0)))
        else:  # suppress active hosts (SN 91bg-like)
            w = w * np.where(xs < thr, 1.0, np.exp(-np.maximum(xs - thr, 0.0)))
    sp = hm.get("ssfr_peak")
    if sp:  # Gaussian in log sSFR (TDEs: green-valley hosts, issue #68)
        w = w * np.exp(-0.5 * ((xs - float(sp["center"])) / float(sp["width"])) ** 2)
    pb = hm.get("psb_boost")
    if pb:  # post-starburst ("E+A") hosts, issue #68; needs the rest-frame colour file
        if psb is None:
            raise ValueError(
                "host_model psb_boost needs rest-frame colours: run "
                "scripts/fetch_cosmos2020_restframe.py (hosts/cosmos2020_restframe.parquet)"
            )
        w = w * np.where(psb, float(pb["factor"]), 1.0)
    mz = hm.get("metallicity")
    if mz:
        w = w * np.exp(-0.5 * ((metal - float(mz["center"])) / float(mz["width"])) ** 2)
    preset = hm.get("preset")
    if preset == "slsn":  # Lokken+23 Eq. 9 (second case made continuous at log M = 10)
        lo = (xs < -10.0) & (logm < 10.0) & (logsfr < -0.5)
        hi = (logm > 10.0) & (logsfr > -0.5)
        w = w * np.where(lo, np.exp(xs + 10.0), np.where(hi, np.exp(-(logm - 10.0)), 1.0))
    elif preset == "tde":  # Lokken+23 Eq. 10, SFR in Msun/yr and M in Msun
        a = (logsfr >= -9.0) & (logm < 11.0)
        b = (logsfr < -9.0) & (logm >= 11.0)
        w = w * np.where(a, np.exp(-logsfr), np.where(b, np.exp(-logm), np.exp(-(logsfr + logm))))
    elif preset is not None:
        raise ValueError(f"Unknown host_model preset {preset!r} (use 'slsn' or 'tde')")
    if hm.get("x1_mass") and x1 is not None and x1 < 0:  # Vincenzi+21, Lokken+23 Eq. 2
        w = w * np.where(logm < 10.0, np.exp(-(x1**2)), 1.0)
    return w


#: Default files of the host library (under ``$ELYNX_DATA_DIR``).
LIBRARY = "hosts/cosmos2020_hostlib.parquet"
HIGHZ_LIBRARY = "hosts/cosmos2020_hostlib_highz.parquet"
NEARBY_LIBRARY = "hosts/nsa_hostlib.parquet"


def _clean_sorted(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a redshift, an i magnitude and a size, sorted by redshift.

    Parameters
    ----------
    df : pandas.DataFrame
        Library rows.

    Returns
    -------
    pandas.DataFrame
    """
    df = df[
        np.isfinite(df["lp_zpdf"]) & np.isfinite(df["hsc_i_mag_auto"]) & (df["flux_radius"] > 0)
    ]
    return df.sort_values("lp_zpdf").reset_index(drop=True)


def read_library(cfg: dict) -> pd.DataFrame:
    """The host-galaxy library of a run, sorted by redshift.

    COSMOS2020 galaxies below z = 4.6 (``library``), then those above it (``highz_library``,
    used if the file exists; issue #67). Each part is sorted on its own, so adding the high-z
    file leaves the order of the others, and so seeded runs below z of about 4.4, unchanged.
    With ``nearby: nsa`` the NSA galaxies (``nearby_library``) are added and the whole table is
    sorted again (stable sort); the column ``source`` is 0 for COSMOS2020 and 1 for NSA.

    Parameters
    ----------
    cfg : dict
        The ``hosts`` section of the run configuration.

    Returns
    -------
    pandas.DataFrame
        One row per galaxy, with the COSMOS2020 host-library columns.
    """
    parts = [_clean_sorted(pd.read_parquet(DATA_DIR / cfg.get("library", LIBRARY)))]
    highz = cfg.get("highz_library", HIGHZ_LIBRARY)
    if highz and (DATA_DIR / highz).exists():
        parts.append(_clean_sorted(pd.read_parquet(DATA_DIR / highz)))
    df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    nearby = cfg.get("nearby")
    if nearby:
        if nearby != "nsa":
            raise ValueError(f"Unknown hosts.nearby {nearby!r} (use 'nsa')")
        path = DATA_DIR / cfg.get("nearby_library", NEARBY_LIBRARY)
        if not path.exists():
            raise FileNotFoundError(
                f"hosts.nearby: nsa needs {path}: run scripts/fetch_ghost.py --only nsa and "
                "scripts/build_nsa_hosts.py"
            )
        near = _clean_sorted(pd.read_parquet(path))
        df = pd.concat(
            [df.assign(source=0), near[[c for c in df.columns if c in near]].assign(source=1)],
            ignore_index=True,
        )
        df = df.sort_values("lp_zpdf", kind="stable").reset_index(drop=True)
    return df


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
        df = read_library(cfg)
        self.df = df
        self._row_of_id = {int(v): k for k, v in enumerate(df["id"].to_numpy())}
        self.z = df["lp_zpdf"].to_numpy()
        mass = 10 ** df["lp_mass_med"].to_numpy()
        sfr = 10 ** np.nan_to_num(df["lp_sfr_med"].to_numpy(), nan=-3.0)
        self.mass, self.sfr = mass, sfr
        self.logm = df["lp_mass_med"].to_numpy(float)
        self.logsfr = np.log10(sfr)
        self.metal = mannucci_metallicity(self.logm, self.logsfr)
        # post-starburst flags from rest-frame U-V, V-J (optional file; only psb_boost uses it)
        rf = DATA_DIR / cfg.get("restframe_library", "hosts/cosmos2020_restframe.parquet")
        self.psb = None
        if rf.exists():
            c = df[["id"]].merge(pd.read_parquet(rf), on="id", how="left")
            self.psb = post_starburst(
                c["rest_uv"].to_numpy(float), c["rest_vj"].to_numpy(float), self.logm
            )
        # nearby hosts from the NSA (issue #67): bright galaxies from the NSA, faint ones
        # from COSMOS2020, each counted per unit of its catalogue's sky area
        self.nearby = None
        if "source" in df:
            src = df["source"].to_numpy(int)
            near = DATA_DIR / cfg.get("nearby_library", NEARBY_LIBRARY)
            from elynx.nsa import library_info

            meta = library_info(near)
            area = np.where(src == 1, meta["area_deg2"], meta["cosmos_area_deg2"])
            self.nearby = {
                "src": src,
                "r": df["hsc_r_mag_auto"].to_numpy(float),
                "dl": self.cosmo.luminosity_distance(np.clip(self.z, 1e-4, None)).value,
                "per_area": 1.0 / area,
                "zmax": float(cfg.get("nearby_zmax", meta["zmax_use"])),
                "rlim": float(meta["r_limit"]),
            }
        # photo-z library
        self.pz = self._load_g18(
            DATA_DIR / cfg.get("photoz_library", "hosts/LSST_photoz_G18.HOSTLIB.gz")
        )
        n_nsa = int((df["source"] == 1).sum()) if "source" in df else 0
        logger.info(
            f"Host library: {len(df) - n_nsa} COSMOS2020 and {n_nsa} NSA galaxies, "
            f"{0 if self.pz is None else len(self.pz)} G18 photo-z entries"
        )

    def ghost_weights(self, name: str, cand: np.ndarray) -> np.ndarray:
        """GHOST grid weights (issue #67) of some library galaxies.

        Parameters
        ----------
        name : str
            Grid name, e.g. ``"ghost_snia"`` (see :func:`elynx.ghost.load_grids`).
        cand : numpy.ndarray
            Row numbers in the library.

        Returns
        -------
        numpy.ndarray
            0 for galaxies without a host spectrum (no rest-frame M_r, g - r).
        """
        from elynx import ghost, hostsed

        if not hasattr(self, "_ghost"):
            grids = ghost.load_grids()
            fit = hostsed.load_fit()
            w = fit[[f"c{k:02d}" for k in range(hostsed.N_TEMPLATES)]].to_numpy(float)
            z = fit["z"].to_numpy(float)
            rf = ghost.restframe_from_weights(w, z, z, self.cosmo)
            rf.index = fit.index.to_numpy()
            rf = rf.reindex(self.df["id"].to_numpy())
            self._ghost = (grids, rf["M_r"].to_numpy(float), rf["g_r"].to_numpy(float))
        grids, mr, gr = self._ghost
        if name not in grids:
            raise ValueError(f"Unknown host_model grid {name!r} (use one of {sorted(grids)})")
        return ghost.grid_weight(grids[name], mr[cand], gr[cand])

    def row_by_id(self, objid: int) -> pd.Series | None:
        """The library row of a COSMOS2020 id.

        Parameters
        ----------
        objid : int
            ``HOSTGAL_OBJID``.

        Returns
        -------
        pandas.Series or None
            None if the id isn't in the library.
        """
        k = self._row_of_id.get(int(objid))
        return None if k is None else self.df.iloc[k]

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

    def nearby_factor(self, z: float, cand: np.ndarray) -> np.ndarray | None:
        """Weights that combine NSA and COSMOS2020 galaxies into one nearby library.

        Below ``nearby_zmax``, a galaxy counts from the NSA if it would be brighter than the
        NSA's limit (r = 17.77) at the transient's redshift, and from COSMOS2020 if it would be
        fainter, so no galaxy is counted twice. Each counts as 1 / (its catalogue's sky area).
        Above ``nearby_zmax`` NSA galaxies get weight 0.

        Parameters
        ----------
        z : float
            The transient's redshift.
        cand : numpy.ndarray
            Row numbers in the library.

        Returns
        -------
        numpy.ndarray or None
            None without ``hosts.nearby``.
        """
        nb = self.nearby
        if nb is None:
            return None
        src = nb["src"][cand]
        if z >= nb["zmax"]:
            return np.where(src == 1, 0.0, 1.0)
        d = float(self.cosmo.luminosity_distance(max(z, 1e-4)).value)
        r_at_z = nb["r"][cand] + 5 * np.log10(d / nb["dl"][cand])
        seen = r_at_z < nb["rlim"]
        keep = np.where(src == 1, seen, ~seen)
        return np.where(keep, nb["per_area"][cand], 0.0)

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
        host_model: dict | None = None,
        x1: np.ndarray | None = None,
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
        host_model : dict, optional
            The class's ``host_model`` section (see :func:`host_model_weights`), plus
            ``placement``: ``sizes`` ("hubble", the default, or "ground": the galaxy size the
            offset is drawn with), ``light_fraction`` ([lo, hi], the part of the host's light the
            transient is drawn from; [0, 0.3] keeps it central, [0.2, 1] keeps it out of the
            middle) and ``hostless_ddlr`` (no host is reported beyond this many half-light
            radii, in the size the offset was drawn with). Without it, the original rules are
            used and results are unchanged.
        x1 : numpy.ndarray, optional
            SALT stretch of each object, for ``host_model.x1_mass``.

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
        hm = host_model
        if hm is not None:
            out["SIM_HOSTLESS"] = np.zeros(n, dtype=np.int64)
            out["SIM_HOST_TRUE_OBJID"] = np.full(n, -999, dtype=np.int64)
            out["SIM_HOST_LOGOH"] = np.full(n, -999.0)
            out["SIM_HOST_LOGSSFR"] = np.full(n, -999.0)
            out["SIM_HOST_LOGMASS"] = np.full(n, -999.0)
            place = hm.get("placement") or {}
            flo, fhi = (float(v) for v in place.get("light_fraction", [0.0, 1.0]))
            hubble = place.get("sizes", "hubble") == "hubble"
            out["SIM_HOST_RE_PLACE"] = np.full(n, -999.0)
            max_ddlr = place.get("hostless_ddlr")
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
            near = self.nearby_factor(float(z[i]), cand)
            if near is not None:
                cand, near = cand[near > 0], near[near > 0]
                if len(cand) == 0:
                    continue
            w = self.rate_weights(cand, hm.get("base", weighting) if hm else weighting)
            if near is not None:
                w = w * near
            if hm is not None:
                w = host_model_weights(
                    self.logm[cand],
                    self.logsfr[cand],
                    self.metal[cand],
                    hm,
                    w,
                    None if x1 is None else float(x1[i]),
                    None if self.psb is None else self.psb[cand],
                )
                if hm.get("grid"):  # hosts matched to GHOST (issue #67)
                    w = w * self.ghost_weights(str(hm["grid"]), cand)
                if not w.sum() > 0:  # no allowed galaxy nearby: fall back to the base rule
                    w = self.rate_weights(cand, hm.get("base", weighting))
                    if near is not None:
                        w = w * near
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
            if hm is None:
                r = rng.gamma(2.0, h)
            else:  # Hubble size by default; HOSTGAL_DDLR stays in ground-based radii
                # NSA sizes are kept: big nearby galaxies are well resolved from the ground,
                # and the ground-to-Hubble relation was fitted only up to about 5 arcsec
                is_nsa = self.nearby is not None and self.nearby["src"][k] == 1
                r_place = float(hst_half_light_radius(r_e)) if hubble and not is_nsa else r_e
                out["SIM_HOST_RE_PLACE"][i] = r_place
                r = r_place / 1.678 * float(light_fraction_radius(rng.uniform(flo, fhi)))
            ang = rng.uniform(0, 2 * np.pi)
            if hm is not None:
                out["SIM_HOST_TRUE_OBJID"][i] = int(row["id"])
                out["SIM_HOST_LOGOH"][i] = self.metal[k]
                out["SIM_HOST_LOGSSFR"][i] = self.logsfr[k] - self.logm[k]
                out["SIM_HOST_LOGMASS"][i] = self.logm[k]
                # measured in the radius the offset was drawn with, as in SCOTCH
                if max_ddlr is not None and r / max(r_place, 1e-3) > float(max_ddlr):
                    # too far out to be matched to its host: reported as hostless
                    out["SIM_HOSTLESS"][i] = 1
                    for b in HOST_MAG_COLS:
                        out[f"HOSTGAL_MAG_{b}"][i] = out[f"HOSTGAL_MAGERR_{b}"][i] = -999.0
                    continue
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
