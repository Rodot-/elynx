"""Live classification spectra from 4MOST, as TiDES will take them (issue #37).

With a ``spectra:`` section in a run file, each object can get one spectrum:

1. **Selection** (TiDES-Live; Frohmaier et al. 2025, Sec. 3.5). In LSST's g, r, i and z data the
   object is detected above ``nsigma`` in at least ``nbands`` bands over at least ``nnights``
   nights, and the observation that completes this is brighter than ``mag_limit``. It is then
   in the 4MOST queue for ``queue_days``; each later observation brighter than ``mag_limit``
   made while it is still queued keeps it there until ``queue_days`` after that observation
   (``queue_extend: renew``), or adds ``queue_days`` to the queue's end (``add``, the literal
   reading of "extending its expiry date by an additional four days").
   Objects outside the 4MOST footprint (``dec_max``, ``b_min``) are never queued.
2. **When 4MOST looks.** ``visits: random`` (default): 4MOST visits the object's field at random
   times, ``visit_gap_days`` apart on average, so the first visit comes an exponentially
   distributed time after selection; if it falls after the queue ends, there is no spectrum.
   ``visits: all``: every queued object is observed ``delay_days`` after selection (or when the
   queue ends, if sooner). One spectrum per object; TiDES does not stack live spectra.
3. **The spectrum.** The model's spectrum at that time, binned by the SNANA 4MOST table
   (``table``; 287 bins of 15 Angstrom, 3,900-8,205 Angstrom) with LightCurveLynx's
   ``Spectrograph``, and noise for an ``exptime`` exposure from the same table
   (``PoissonSpectrographNoiseModel``). With ``host_light`` the host's light inside the fibre is
   added (see :func:`fibre_host_share`).
4. **Quality.** ``SPEC_SNR15``: the mean expected S/N per 15 Angstrom bin over
   ``snr_wave`` (TiDES Sec. 4.2: classifiable at >= 5). With ``specz`` a classifiable spectrum
   gives the object a redshift when its host has none (error ``specz_err`` (1 + z)).

Fluxes are f_lambda in erg/s/cm^2/Angstrom.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Defaults of the ``spectra:`` run section.
SPECTRA_DEFAULTS: dict = {
    "table": "sndata_root/extracted/spectrograph_tables/4MOST_SPECTROGRAPH.DAT",
    "survey": "LSST",
    "bands": ["g", "r", "i", "z"],
    "nsigma": 5.0,
    "nbands": 3,
    "nnights": 2,
    "mag_limit": 22.5,
    "queue_days": 4.0,
    "queue_extend": "add",
    "visits": "random",
    "visit_gap_days": 14.0,
    "delay_days": 2.0,
    "exptime": 2700.0,
    "dec_max": 5.0,
    "b_min": 15.0,
    "host_light": True,
    "fibre_diameter": 1.45,
    "seeing": 0.8,
    "snr_wave": [4500.0, 8000.0],
    "snr_classify": 5.0,
    "specz": True,
    "specz_err": 0.005,
}

#: FLUXCAL zero point (FLUXCAL = 10^(-0.4 (m - 27.5))).
_FLUXCAL_ZP = 27.5
#: PHOTFLAG bit of a detection.
_DETECT = 4096


def spectra_settings(cfg: dict | None) -> dict:
    """The ``spectra:`` settings with defaults filled in.

    Parameters
    ----------
    cfg : dict or None
        The run file's ``spectra`` section.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        For unknown keys or an unknown ``visits`` value.
    """
    cfg = dict(cfg or {})
    unknown = set(cfg) - set(SPECTRA_DEFAULTS) - {"enabled"}
    if unknown:
        raise ValueError(f"Unknown spectra settings: {sorted(unknown)}")
    out = {**SPECTRA_DEFAULTS, **cfg}
    if out["queue_extend"] not in ("renew", "add"):
        raise ValueError(
            f"spectra.queue_extend must be 'renew' or 'add', not {out['queue_extend']!r}"
        )
    if out["visits"] not in ("random", "all"):
        raise ValueError(f"spectra.visits must be 'random' or 'all', not {out['visits']!r}")
    return out


def live_queue(phot: pd.DataFrame, settings: dict) -> tuple[float, float] | None:
    """When an object enters and leaves the TiDES-Live queue.

    Parameters
    ----------
    phot : pandas.DataFrame
        The object's photometry (``SURVEY``, ``BAND``, ``MJD``, ``FLUXCAL``, ``FLUXCALERR``).
    settings : dict
        From :func:`spectra_settings`.

    Returns
    -------
    tuple of float or None
        (selection MJD, queue end MJD); None if never selected.
    """
    s = settings
    p = phot[(phot["SURVEY"] == s["survey"]) & phot["BAND"].isin(s["bands"])]
    if p.empty:
        return None
    p = p.sort_values("MJD")
    mjd = p["MJD"].to_numpy(float)
    flux = p["FLUXCAL"].to_numpy(float)
    err = p["FLUXCALERR"].to_numpy(float)
    band = p["BAND"].to_numpy()
    bright = flux >= 10 ** (-0.4 * (s["mag_limit"] - _FLUXCAL_ZP))
    sig = (err > 0) & (flux > s["nsigma"] * err)
    bands: set = set()
    nights: set = set()
    t_sel = None
    for k in range(len(mjd)):
        if sig[k]:
            bands.add(band[k])
            nights.add(np.floor(mjd[k]))
        if bright[k] and len(bands) >= s["nbands"] and len(nights) >= s["nnights"]:
            t_sel = mjd[k]
            start = k
            break
    if t_sel is None:
        return None
    end = t_sel + s["queue_days"]
    for k in range(start + 1, len(mjd)):
        if mjd[k] > end:
            break
        if bright[k]:  # renew: until queue_days after it; add: queue_days more
            end = (
                end + s["queue_days"]
                if s["queue_extend"] == "add"
                else max(end, mjd[k] + s["queue_days"])
            )
    return float(t_sel), float(end)


def spectrum_time(queue: tuple[float, float], settings: dict, rng: np.random.Generator):
    """MJD of the 4MOST spectrum, or None if 4MOST doesn't come while the object is queued.

    Parameters
    ----------
    queue : tuple of float
        From :func:`live_queue`.
    settings : dict
    rng : numpy.random.Generator

    Returns
    -------
    float or None
    """
    t0, t1 = queue
    if settings["visits"] == "all":
        return float(min(t0 + settings["delay_days"], t1))
    t = t0 + rng.exponential(settings["visit_gap_days"])
    return float(t) if t <= t1 else None


def _point_in_fibre(d: np.ndarray, radius: float, sigma: float) -> np.ndarray:
    """Share of a point source's light inside a round fibre.

    For a Gaussian PSF centred ``d`` arcsec from the fibre centre (the Rice distribution's cdf).
    """
    from scipy.stats import ncx2

    return np.asarray(ncx2.cdf((radius / sigma) ** 2, 2, (np.asarray(d) / sigma) ** 2))


def fibre_host_share(sep: float, r_e: float, settings: dict, n_r: int = 160, n_t: int = 72):
    """Host light inside the fibre, relative to its total, divided by a point source's share.

    The host is a round exponential disk (half-light radius ``r_e``, scale length
    ``r_e / 1.678``, as for host noise) whose centre is ``sep`` arcsec from the fibre, which is
    centred on the transient. Each part of the disk is blurred by a Gaussian seeing of FWHM
    ``seeing``. Dividing by the point-source share turns the host light into the flux of a point
    source that puts as much light into the fibre: the SNANA table is for point sources.

    Parameters
    ----------
    sep, r_e : float
        Arcsec.
    settings : dict
    n_r, n_t : int
        Integration points in radius and angle.

    Returns
    -------
    float
        Multiply the host's total flux by this.
    """
    radius = 0.5 * settings["fibre_diameter"]
    sigma = settings["seeing"] / 2.3548
    h = max(r_e, 1e-3) / 1.678
    # integrate in polar coordinates around the host centre; the disk's light within radius x
    # is 1 - (1 + x/h) exp(-x/h), so sample its quantiles for even weights
    q = (np.arange(n_r) + 0.5) / n_r
    from scipy.special import lambertw

    x = -h * (np.real(lambertw((q - 1) / math.e, -1)) + 1)  # inverse of the enclosed-light curve
    th = (np.arange(n_t) + 0.5) * 2 * np.pi / n_t
    xx = x[:, None] * np.cos(th)[None, :] - sep
    yy = x[:, None] * np.sin(th)[None, :]
    share = _point_in_fibre(np.hypot(xx, yy), radius, sigma).mean()
    return float(share / _point_in_fibre(np.zeros(1), radius, sigma)[0])


class _ExposureTable:
    """The one value the noise model reads from an observation table."""

    def __init__(self, exptime: float):
        self.exptime = float(exptime)

    def get_value_per_row(self, col, indices=None, default=None):
        n = 1 if indices is None else len(np.atleast_1d(indices))
        return np.full(n, self.exptime)


class SpectrumMaker:
    """The 4MOST spectrograph and its noise, ready to make spectra.

    Parameters
    ----------
    settings : dict
        From :func:`spectra_settings`.
    data_dir : Path
        ``ELYNX_DATA_DIR`` (``table`` is relative to it unless absolute).
    """

    def __init__(self, settings: dict, data_dir: Path):
        from lightcurvelynx.astro_utils.spectrograph import Spectrograph
        from lightcurvelynx.noise_models.spectrograph_noise_models import (
            PoissonSpectrographNoiseModel,
        )

        self.settings = settings
        path = Path(settings["table"])
        path = path if path.is_absolute() else Path(data_dir) / path
        if not path.exists():
            raise FileNotFoundError(
                f"spectra needs {path}: run scripts/fetch_sndata_root.py (SNANA's public data)"
            )
        self.spectrograph = Spectrograph.from_snana_file(str(path), compute_smear=True)
        self.noise = PoissonSpectrographNoiseModel(str(path), compute_smear=True)
        sg = self.spectrograph
        self.query_waves = np.asarray(sg.query_waves, float)
        self.wave_min = np.asarray(sg.waves_min, float)
        self.wave_max = np.asarray(sg.waves_max, float)
        self.wave = np.asarray(sg.bin_centers, float)
        self.width = self.wave_max - self.wave_min
        lo, hi = settings["snr_wave"]
        self.snr_bins = (self.wave >= lo) & (self.wave <= hi)

    def make(self, sed_sn: np.ndarray, sed_host: np.ndarray, rng: np.random.Generator) -> dict:
        """One noisy spectrum.

        Parameters
        ----------
        sed_sn, sed_host : numpy.ndarray
            f_nu [nJy] of the transient and of the host light in the fibre (point-source
            equivalent) at :attr:`query_waves`.
        rng : numpy.random.Generator

        Returns
        -------
        dict
            ``FLUX``, ``FLUXERR``, ``SIM_FLUX_TRUE``, ``SIM_FLUX_HOST`` (float32 f_lambda per
            bin) and ``SNR15`` (mean expected S/N over ``snr_wave``).
        """
        total = (np.asarray(sed_sn, float) + np.asarray(sed_host, float))[None, :]
        f_tot = self.spectrograph.evaluate(total)
        f_sn = self.spectrograph.evaluate(np.asarray(sed_sn, float)[None, :])
        f_host = self.spectrograph.evaluate(np.asarray(sed_host, float)[None, :])
        noisy, err = self.noise.apply_noise(
            f_tot,
            obs_table=_ExposureTable(self.settings["exptime"]),
            indices=np.array([0]),
            rng=rng,
            sed=total,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.where(err[0] > 0, f_tot[0] / err[0], 0.0)
        per_a = 1.0 / self.width
        return {
            "FLUX": (noisy[0] * per_a).astype(np.float32),
            "FLUXERR": (err[0] * per_a).astype(np.float32),
            "SIM_FLUX_TRUE": (f_sn[0] * per_a).astype(np.float32),
            "SIM_FLUX_HOST": (f_host[0] * per_a).astype(np.float32),
            "SNR15": float(np.mean(snr[self.snr_bins])),
        }


def transient_sed(spec: Any, state: Any, params: dict, t_model: float, waves: np.ndarray):
    """The transient's observed f_nu [nJy] at one time, zero outside the model's range.

    Parameters
    ----------
    spec : elynx.models.factory.ModelSpec
    state : object
        The object's sampled model state.
    params : dict
        The object's parameters.
    t_model : float
        Model time [MJD].
    waves : numpy.ndarray
        Observed wavelengths [Angstrom].

    Returns
    -------
    tuple
        (f_nu array, (lowest, highest) observed wavelength the model covers).
    """
    z = float(np.ravel(spec.model.get_param(state, "redshift"))[0])
    lo, hi = spec.wave_range(params)
    ok = (waves >= lo * (1 + z)) & (waves <= hi * (1 + z))
    sed = np.asarray(spec.sed(np.array([t_model]), waves, state, params), float).reshape(-1)
    sed = np.where(ok, np.nan_to_num(sed), 0.0)
    if spec.clip_negative:
        sed = np.clip(sed, 0.0, None)
    return sed, (float(lo * (1 + z)), float(hi * (1 + z)))


_MAKERS: dict = {}


def get_maker(cfg: dict | None, data_dir: Path | None = None) -> SpectrumMaker:
    """A :class:`SpectrumMaker` for a ``spectra:`` section, made once per process.

    Parameters
    ----------
    cfg : dict or None
        The run file's ``spectra`` section.
    data_dir : Path, optional
        Default: ``ELYNX_DATA_DIR``.

    Returns
    -------
    SpectrumMaker
    """
    if data_dir is None:
        from . import DATA_DIR

        data_dir = DATA_DIR
    settings = spectra_settings(cfg)
    key = (repr(sorted(settings.items())), str(data_dir))
    if key not in _MAKERS:
        _MAKERS[key] = SpectrumMaker(settings, Path(data_dir))
    return _MAKERS[key]


#: HEAD columns every object gets when spectra are on (-9: none).
HEAD_COLUMNS = (
    "SPEC_MJD",
    "SPEC_SNR15",
    "SPEC_Z",
    "SPEC_Z_ERR",
    "SIM_SPEC_PHASE",
    "SIM_SPEC_WAVE_MIN",
    "SIM_SPEC_WAVE_MAX",
    "SIM_SPEC_HOSTSHARE",
)


def finish_spectra(
    records: list[dict], maker: SpectrumMaker, use_hosts: bool = True, set_redshift: bool = True
) -> None:
    """Add host light and noise to the pending spectra of a batch; fill the HEAD columns.

    Runs after hosts (and their spectra) are assigned. Sets ``record["spectrum"]`` for objects
    with a spectrum. A classifiable spectrum (``SPEC_SNR15 >= snr_classify``) gives ``SPEC_Z``,
    which becomes the object's redshift (``REDSHIFT_FINAL_SOURCE = "specz_sn"``) when its host
    has no spec-z.

    Parameters
    ----------
    records : list of dict
        From :func:`elynx.simulate.simulate_batch`, each with ``spec_pending``.
    maker : SpectrumMaker
    use_hosts : bool, default True
        Hosts were assigned (their light can be added).
    set_redshift : bool, default True
        Let ``SPEC_Z`` replace the redshift of objects whose host has no spec-z.
    """
    from .hostsed import WEIGHT_COLUMNS, object_spectra

    s = maker.settings
    for r in records:
        head = r["head"]
        pend = r.pop("spec_pending", None)
        for c in HEAD_COLUMNS:
            head[c] = -9.0
        if pend is None:
            continue
        rng = pend["rng"]
        host = np.zeros(len(maker.query_waves))
        share = 0.0
        if s["host_light"] and use_hosts and WEIGHT_COLUMNS[0] in head:
            sep, ddlr = float(head.get("HOSTGAL_SNSEP", -9)), float(head.get("HOSTGAL_DDLR", -9))
            if ddlr > 0 and sep >= 0:
                fnu = object_spectra(pd.DataFrame([head]), wave=maker.query_waves)[0]
                if np.all(np.isfinite(fnu)):
                    share = fibre_host_share(sep, sep / ddlr, s)
                    host = np.asarray(fnu, float) * 1000.0 * share  # microJy -> nJy
        out = maker.make(pend["sed"], host, rng)
        z = float(r["z"])
        head["SPEC_MJD"] = pend["MJD"]
        head["SPEC_SNR15"] = out["SNR15"]
        head["SIM_SPEC_PHASE"] = (pend["MJD"] - float(head["SIM_PEAKMJD"])) / (1 + z)
        head["SIM_SPEC_WAVE_MIN"], head["SIM_SPEC_WAVE_MAX"] = pend["wave"]
        head["SIM_SPEC_HOSTSHARE"] = share
        if s["specz"] and out["SNR15"] >= s["snr_classify"]:
            err = s["specz_err"] * (1 + z)
            zs = max(z + rng.normal(0.0, err), 1e-4)
            head["SPEC_Z"], head["SPEC_Z_ERR"] = zs, err
            confirmed = int(head.get("SIM_SPEC_CONFIRMED", 0)) == 1  # already has its own (#135)
            if set_redshift and float(head.get("HOSTGAL_SPECZ", -9)) <= 0 and not confirmed:
                head["REDSHIFT_HELIO"] = head["REDSHIFT_FINAL"] = zs
                head["REDSHIFT_HELIO_ERR"] = head["REDSHIFT_FINAL_ERR"] = err
                if "REDSHIFT_FINAL_SOURCE" in head:
                    head["REDSHIFT_FINAL_SOURCE"] = "specz_sn"
        r["spectra_cfg"] = {k: v for k, v in s.items()}  # the chunk writer rebuilds the bins
        r["spectrum"] = {
            "MJD": pend["MJD"],
            "EXPTIME": float(s["exptime"]),
            **{k: out[k] for k in ("FLUX", "FLUXERR", "SIM_FLUX_TRUE", "SIM_FLUX_HOST")},
        }


def spectra_frame(records: list[dict]) -> pd.DataFrame | None:
    """One row per spectrum of a chunk (``SNID``, ``MJD``, ``EXPTIME`` and the flux arrays)."""
    rows = [
        {"SNID": str(r["head"]["SNID"]), **r["spectrum"]} for r in records if r.get("spectrum")
    ]
    return pd.DataFrame(rows) if rows else None


def write_spectra(df: pd.DataFrame, path: Path, maker: SpectrumMaker, provenance=None) -> None:
    """Write ``<stem>_SPEC.parquet``: the bin edges go in the file's metadata."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    t = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(t.schema.metadata or {})
    meta[b"elynx_spectra"] = json.dumps(
        {
            "wave_min": maker.wave_min.tolist(),
            "wave_max": maker.wave_max.tolist(),
            "flux_unit": "erg/s/cm^2/Angstrom",
            "instrument": "4MOST",
            "settings": {k: v for k, v in maker.settings.items() if k != "table"},
            "table": Path(maker.settings["table"]).name,
            **({"provenance": {k: str(v) for k, v in provenance.items()}} if provenance else {}),
        }
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t.replace_schema_metadata(meta), path)


def read_spectra(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read a ``<stem>_SPEC.parquet`` file.

    Returns
    -------
    tuple
        The spectra (one row each) and the metadata (``wave_min``, ``wave_max``, settings).
    """
    import json

    import pyarrow.parquet as pq

    t = pq.read_table(path)
    meta = json.loads((t.schema.metadata or {}).get(b"elynx_spectra", b"{}"))
    return t.to_pandas(), meta


# ----------------------------------------------------------------------------- existing datasets
#: Every HEAD column spectra add (``add_spectra`` replaces them all).
ALL_HEAD_COLUMNS = ("SIM_SPEC_QUEUED", "SIM_SPEC_MJD_QUEUE", *HEAD_COLUMNS)
_ADD: dict | None = None  # per-class context for forked workers


def _read_for_queue(model_dir: Path, stem: str, s: dict) -> dict:
    """HEAD and only the PHOT rows the live queue looks at (one survey, its bands).

    PHOT files with many surveys are large (hundreds of MB for long-lived classes with randomized
    surveys); reading them whole, with the noiseless grid, needs more memory than a small machine
    has. Parquet chunks are read with a row filter; FITS chunks fall back to a full read.
    """
    from .io import chunk_format, read_chunk

    model_dir = Path(model_dir)
    if chunk_format(model_dir, stem) not in ("both", "parquet"):
        ch = read_chunk(model_dir, stem)
        return {"head": ch["head"], "phot": ch["phot"]}
    pq_dir = model_dir / "parquet"
    head = pd.read_parquet(pq_dir / f"{stem}_HEAD.parquet")
    phot = pd.read_parquet(
        pq_dir / f"{stem}_PHOT.parquet",
        columns=["SNID", "SURVEY", "BAND", "MJD", "FLUXCAL", "FLUXCALERR"],
        filters=[("SURVEY", "==", s["survey"]), ("BAND", "in", list(s["bands"]))],
    )
    return {"head": head, "phot": phot}


def spectra_for_chunk(ctx: dict, model_dir: Path, stem: str) -> dict:
    """Make the spectra of one chunk of an existing dataset and write them.

    Rewrites the chunk's HEAD files (Parquet and FITS) with :data:`ALL_HEAD_COLUMNS` (and, with
    ``set_redshift``, the redshift columns) and writes ``parquet/<stem>_SPEC.parquet``.

    Returns
    -------
    dict
        ``n``, ``queued``, ``spectra`` and ``head`` (the new HEAD table).
    """
    from .augment import light_redshift, rebuild_states
    from .hostsed import _rewrite_head_fits, _rewrite_head_parquet
    from .io import chunk_format
    from .specz import in_footprint

    spec, maker, cosmo = ctx["spec"], ctx["maker"], ctx["cosmo"]
    s = maker.settings
    ch = _read_for_queue(model_dir, stem, s)
    head = ch["head"].drop(columns=list(ALL_HEAD_COLUMNS), errors="ignore").copy()
    phot = ch["phot"]
    groups = dict(tuple(phot.groupby("SNID", sort=False)))
    states, params = rebuild_states(spec, head, cosmo)
    z_light = light_redshift(head)
    fp = in_footprint(head["RA"], head["DEC"], s["dec_max"], s["b_min"])
    records = []
    for i, h in enumerate(head.to_dict("records")):
        snid = str(h["SNID"])
        p = groups.get(snid)
        queue = live_queue(p, s) if fp[i] and p is not None and len(p) else None
        rng = np.random.default_rng([int(ctx["seed"]), int(snid), 37])
        t_spec = spectrum_time(queue, s, rng) if queue is not None else None
        h["SIM_SPEC_QUEUED"] = int(queue is not None)
        h["SIM_SPEC_MJD_QUEUE"] = queue[0] if queue is not None else -9.0
        pend = None
        if t_spec is not None:
            sed, wr = transient_sed(spec, states[i], params[i], t_spec, maker.query_waves)
            pend = {"MJD": t_spec, "sed": sed, "wave": wr, "rng": rng}
        records.append({"head": h, "spec_pending": pend, "z": float(z_light[i])})
    finish_spectra(
        records, maker, use_hosts="HOSTGAL_SNSEP" in head, set_redshift=ctx["set_redshift"]
    )
    new = pd.DataFrame([r["head"] for r in records])
    cols = list(ALL_HEAD_COLUMNS)
    if ctx["set_redshift"]:
        cols += [
            c
            for c in (
                "REDSHIFT_HELIO",
                "REDSHIFT_HELIO_ERR",
                "REDSHIFT_FINAL",
                "REDSHIFT_FINAL_ERR",
                "REDSHIFT_FINAL_SOURCE",
            )
            if c in new
        ]
    out = new[cols].reset_index(drop=True)
    fmt = chunk_format(model_dir, stem)
    if fmt in ("both", "parquet"):
        _rewrite_head_parquet(model_dir / "parquet" / f"{stem}_HEAD.parquet", out)
    if fmt in ("both", "fits"):
        _rewrite_head_fits(model_dir / f"{stem}_HEAD.FITS.gz", out)
    sp_path = model_dir / "parquet" / f"{stem}_SPEC.parquet"
    frame = spectra_frame(records)
    if frame is not None:
        write_spectra(frame, sp_path, maker, ch.get("provenance"))
    elif sp_path.exists():
        sp_path.unlink()
    full = pd.concat([ch["head"].drop(columns=cols, errors="ignore"), out], axis=1)
    return {
        "n": len(new),
        "queued": int(new["SIM_SPEC_QUEUED"].sum()),
        "spectra": int((new["SPEC_MJD"] > 0).sum()),
        "head": full,
    }


def _add_worker(args: tuple[str, str]) -> dict:
    assert _ADD is not None
    return spectra_for_chunk(_ADD, Path(args[0]), args[1])


def add_spectra(
    dataset: Path,
    cfg: dict | None = None,
    classes: list[str] | None = None,
    jobs: int = 1,
    seed: int = 0,
    set_redshift: bool = False,
    log=print,
) -> dict:
    """Add 4MOST live spectra to an existing dataset.

    Each object's model is rebuilt from its HEAD values (as ``elynx add-survey`` does), so the
    spectra are those a new run would make, apart from the random numbers. Running it again
    replaces them. Light curves, hosts and other values are unchanged; with ``set_redshift`` a
    classifiable spectrum also replaces the redshift of objects whose host has no spec-z.

    Parameters
    ----------
    dataset : Path
        Dataset folder (holds ``A_DATASET.json``).
    cfg : dict, optional
        ``spectra:`` settings (default: the defaults).
    classes : list of str, optional
        Only these classes.
    jobs : int, default 1
        Worker processes.
    seed : int, default 0
        Seed of the spectra's random numbers.
    set_redshift : bool, default False
    log : callable

    Returns
    -------
    dict
        Counts per class and timing.
    """
    import datetime
    import json
    import time

    from astropy.cosmology import FlatLambdaCDM

    from . import recipe
    from .config import load_class_config
    from .io import chunk_stems, write_dump
    from .models.factory import build_model
    from .models.sed_extension import apply_sed_extension
    from .pipeline import negative_flux

    global _ADD
    t0 = time.time()
    ddir = Path(dataset)
    meta_file = ddir / "A_DATASET.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"{ddir} is not an elynx dataset (no A_DATASET.json)")
    meta = json.loads(meta_file.read_text())
    fp = meta["fingerprint"]
    run_cfg = meta.get("config") or fp
    cosmo = FlatLambdaCDM(H0=run_cfg["cosmology"]["H0"], Om0=run_cfg["cosmology"]["Om0"])
    maker = get_maker(cfg)
    prefix = meta["genversion"]
    done: dict = {}
    totals = {"n": 0, "queued": 0, "spectra": 0, "classifiable": 0}
    from elynx import runs

    mdirs = [
        p
        for p in sorted(ddir.iterdir())
        if p.is_dir()
        and p.name.startswith(prefix + "_")
        and (not classes or p.name[len(prefix) + 1 :] in classes)
    ]
    for i_class, mdir in enumerate(mdirs, 1):
        cname = mdir.name[len(prefix) + 1 :]
        runs.step(cname, i_class, len(mdirs))
        stems = chunk_stems(mdir)
        if not stems:
            continue
        spec = build_model(load_class_config(cname))
        spec.clip_negative = negative_flux(fp) == "zero"
        apply_sed_extension(spec, fp)
        _ADD = {
            "spec": spec,
            "maker": maker,
            "cosmo": cosmo,
            "seed": seed,
            "set_redshift": set_redshift,
        }
        if jobs <= 1 or len(stems) <= 1:
            res = [spectra_for_chunk(_ADD, mdir, st) for st in stems]
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(
                max_workers=min(jobs, len(stems)), mp_context=mp.get_context("fork")
            ) as ex:
                res = list(ex.map(_add_worker, [(str(mdir), st) for st in stems]))
        hdf = pd.concat([r["head"] for r in res], ignore_index=True)
        write_dump(
            hdf.drop(columns=["PTROBS_MIN", "PTROBS_MAX"], errors="ignore"), mdir, mdir.name
        )
        n_good = int((hdf["SPEC_SNR15"] >= maker.settings["snr_classify"]).sum())
        c = {
            "n": len(hdf),
            "queued": sum(r["queued"] for r in res),
            "spectra": sum(r["spectra"] for r in res),
            "classifiable": n_good,
        }
        for k in totals:
            totals[k] += c[k]
        done[cname] = c
        log(
            f"  {cname}: {c['n']} objects, {c['queued']} queued, {c['spectra']} spectra, "
            f"{n_good} classifiable"
        )
    made = datetime.datetime.now().isoformat(timespec="seconds")
    summary = {
        "made": made,
        "settings": {k: v for k, v in maker.settings.items()},
        "seed": seed,
        "set_redshift": set_redshift,
        **totals,
        "classes": done,
        "seconds": round(time.time() - t0, 1),
    }
    meta.setdefault("spectra", []).append(summary)
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    with open(ddir / "A_HISTORY.TXT", "a") as fh:
        fh.write(
            f"{made} add-spectra: {totals['spectra']} spectra ({totals['classifiable']} "
            f"classifiable) of {totals['n']} objects (4MOST, seed {seed})\n"
        )
    recipe.record_done(
        ddir,
        "spectra",
        {"classes": classes, "spectra": cfg or {}, "seed": seed, "set_redshift": set_redshift},
        made={k: v["n"] for k, v in done.items()},
        log=log,
    )
    return summary
