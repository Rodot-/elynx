"""Host-galaxy images for existing datasets (``elynx add-host-images``).

Each host galaxy gets two small, high-resolution pictures ("stamps"), made with GalSim from the
COSMOS HST (ACS F814W) sample:

* ``hst``: the real Hubble image of the galaxy, or of a look-alike (see below);
* ``sersic``: a smooth model of the same galaxy (GalSim's bulge+disk / Sersic fit).

Most of our COSMOS2020 hosts are **not** in GalSim's HST sample (it holds about one galaxy in
three, even among bright ones). A host that is in it (within 0.3") gets its own image
(``MATCH = exact``). Every other host gets the HST galaxy closest to it in i-band magnitude,
Hubble-equivalent size and redshift (``MATCH = lookalike``), stretched to the host's size.

Stamps are stored once per host, at the host library redshift. Everything that depends on the
object (rotation, size change with redshift, brightness shift) is a few numbers per object; the
picture a survey would see is drawn from them when it is needed (``elynx_data.host_images``),
so new surveys need no new files.

**No stored value changes.** Each object keeps its offset from its host. The galaxy picture is
turned (a free choice: real galaxies point any way on the sky) to the angle where that offset
lands on the most light; ``FIT_HST`` / ``FIT_SERSIC`` give the light there relative to the
galaxy's brightest point, so users can see how well each object sits on its host.

Files written to ``<dataset>/HOSTIMG/``:

``hosts.parquet``     one row per host galaxy (library values, stamp pixel size, ...)
``objects.parquet``   one row per object (host row, rotation, size scale, magnitude shift, ...)
``stamps_hst.npy``    float16 array (n_hosts, N, N); each stamp scaled so its maximum is 1
``stamps_sersic.npy`` the same for the smooth models
``HOSTIMG.json``      settings, versions and counts
``README``            what the files hold

Stamp orientation: row index grows to the north, column index to the east (``x`` = east
offset, ``y`` = north offset). Images are mirror images of the usual sky display (east left);
that doesn't matter for training, and the same rule is used when drawing survey images.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

from elynx import DATA_DIR, recipe
from elynx.hosts import COSMOS_PIXEL_SCALE, read_library
from elynx.io import chunk_stems
from elynx.nsa import ID_OFFSET as NSA_ID_OFFSET

#: COSMOS2020 magnitude columns stored per host, and their effective wavelengths [Angstrom].
HOST_SED_BANDS = {
    "cfht_u_mag_auto": 3709.0,
    "hsc_g_mag_auto": 4798.0,
    "hsc_r_mag_auto": 6218.0,
    "hsc_i_mag_auto": 7727.0,
    "hsc_z_mag_auto": 8908.0,
    "hsc_y_mag_auto": 9775.0,
    "uvista_y_mag_auto": 10214.0,
    "uvista_j_mag_auto": 12535.0,
    "uvista_h_mag_auto": 16453.0,
    "uvista_ks_mag_auto": 21540.0,
}
GALSIM_PIXEL_SCALE = 0.03  # arcsec per pixel of the HST stamps and of FLUX_RADIUS in the fits
MATCH_RADIUS = 0.3  # arcsec
# typical magnitude offset (GalSim F814W MAG - COSMOS2020 HSC i) of exact matches
I_TO_F814W = 0.10
STAMP_PIXELS = 128
STAMP_HALF_WIDTH_HLR = 8.0  # a stamp spans +- this many half-light radii
MIN_PIXEL_SCALE, MAX_PIXEL_SCALE = 0.03, 0.2  # arcsec
REF_PSF_FWHM = 0.12  # arcsec; just wider than the HST PSF, so GalSim can re-blur exactly
N_ANGLES = 72
VERSION = 1


def galsim_dir() -> Path:
    """The folder of the downloaded GalSim COSMOS 25.2 sample.

    Returns
    -------
    Path

    Raises
    ------
    FileNotFoundError
        When the sample hasn't been downloaded (``galsim_download_cosmos -s 25.2 -d
        data/galsim_cosmos --nolink``).
    """
    root = DATA_DIR / "galsim_cosmos"
    hits = sorted(root.glob("*/real_galaxy_catalog_25.2.fits"))
    if not hits:
        raise FileNotFoundError(
            f"no GalSim COSMOS sample in {root}; download it with "
            f"`galsim_download_cosmos -s 25.2 -d {root} --nolink`"
        )
    return hits[0].parent


def _xyz(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def galsim_table(gdir: Path) -> pd.DataFrame:
    """The GalSim sample's positions, magnitudes, sizes and redshifts.

    Parameters
    ----------
    gdir : Path
        From :func:`galsim_dir`.

    Returns
    -------
    pandas.DataFrame
        ``ra``, ``dec``, ``mag`` (F814W), ``r50`` and ``rflux`` (FLUX_RADIUS, about the
        half-light radius [arcsec]), ``z`` and ``viable`` (the Sersic fit is usable: GalSim calls
        it viable and its half-light radius is within 3x of FLUX_RADIUS); row ``i`` is GalSim
        catalogue index ``i``.
    """
    from astropy.io import fits

    with fits.open(gdir / "real_galaxy_catalog_25.2.fits") as h:
        g = h[1].data
        ra, dec, mag = (np.asarray(g[c], float) for c in ("RA", "DEC", "MAG"))
    with fits.open(gdir / "real_galaxy_catalog_25.2_fits.fits") as h:
        f = h[1].data
        rflux = np.asarray(f["flux_radius"], float) * GALSIM_PIXEL_SCALE
        hlr = np.asarray(f["hlr"], float)[:, 0]
        z = np.asarray(f["zphot"], float)
        viable = np.asarray(f["viable_sersic"], bool)
    # FLUX_RADIUS is a direct measurement; a few Sersic fits failed (half-light radii of
    # 10-170" for faint galaxies), so a fit counts only if it agrees with it within 3x
    ok_fit = viable & (hlr > rflux / 3) & (hlr < rflux * 3)
    return pd.DataFrame(
        {"ra": ra, "dec": dec, "mag": mag, "r50": rflux, "rflux": rflux, "z": z, "viable": ok_fit}
    )


def match_hosts(hosts: pd.DataFrame, gal: pd.DataFrame) -> pd.DataFrame:
    """Pick an HST galaxy for each host: itself when in the sample, else a look-alike.

    Parameters
    ----------
    hosts : pandas.DataFrame
        Host library rows: ``ra``, ``dec``, ``flux_radius`` (0.15" pixels), ``lp_zpdf`` and
        ``hsc_i_mag_auto``.
    gal : pandas.DataFrame
        From :func:`galsim_table`.

    Returns
    -------
    pandas.DataFrame
        ``GALSIM_INDEX``, ``MATCH`` (``exact`` / ``lookalike``), ``MATCH_SEP_ARCSEC`` (exact
        only, else -1), ``HST_R50`` (half-light radius the stamp is drawn with [arcsec]) and
        ``DILATE`` (stretch applied to the HST galaxy).
    """
    from scipy.spatial import cKDTree

    d, j = cKDTree(_xyz(gal.ra.to_numpy(), gal.dec.to_numpy())).query(
        _xyz(hosts.ra.to_numpy(), hosts.dec.to_numpy())
    )
    sep = np.degrees(d) * 3600.0
    exact = sep < MATCH_RADIUS
    # ground-based FLUX_RADIUS -> HST FLUX_RADIUS, fitted on the exact matches
    r_ground = np.clip(hosts.flux_radius.to_numpy() * COSMOS_PIXEL_SCALE, 1e-3, None)
    lg, lh = (
        np.log10(r_ground[exact]),
        np.log10(np.clip(gal.rflux.to_numpy()[j[exact]], 1e-3, None)),
    )
    coef = np.polyfit(lg, lh, 2) if exact.sum() > 50 else np.array([0.0, 1.0, np.log10(0.52)])
    r_hst = 10 ** np.polyval(coef, np.log10(r_ground))
    # NSA hosts (issue #67): big nearby galaxies, sized as measured (the ground-to-HST relation
    # is fitted on COSMOS2020 galaxies up to about 5 arcsec)
    is_nsa = (
        hosts["id"].to_numpy(np.int64) >= NSA_ID_OFFSET
        if "id" in hosts
        else np.zeros(len(hosts), bool)
    )
    r_hst = np.where(is_nsa, r_ground, r_hst)

    def feat(mag, r, z):
        return np.c_[mag / 0.25, np.log10(np.clip(r, 1e-3, None)) / 0.05, z / 0.05]

    tree = cKDTree(feat(gal.mag.to_numpy(), gal.rflux.to_numpy(), gal.z.to_numpy()))
    _, k = tree.query(
        feat(hosts.hsc_i_mag_auto.to_numpy() + I_TO_F814W, r_hst, hosts.lp_zpdf.to_numpy())
    )
    idx = np.where(exact, j, k)
    dilate = np.where(exact, 1.0, r_hst / np.clip(gal.rflux.to_numpy()[k], 1e-3, None))
    dilate = np.clip(dilate, 0.25, 4.0)
    return pd.DataFrame(
        {
            "GALSIM_INDEX": idx.astype(np.int64),
            "MATCH": np.where(exact, "exact", "lookalike"),
            "MATCH_SEP_ARCSEC": np.where(exact, sep, -1.0),
            "HST_R50": gal.r50.to_numpy()[idx] * dilate,
            "DILATE": dilate,
        }
    )


# ----------------------------------------------------------------------------- stamps
_CAT = None


def _init_worker(gdir: str) -> None:
    global _CAT
    import galsim

    _CAT = galsim.COSMOSCatalog(dir=gdir, exclusion_level="none")


def _draw_one(gidx: int, dilate: float, scale: float, psf_fwhm: float, kind: str, seed: int):
    import galsim

    assert _CAT is not None
    if kind == "sersic_size":
        rng = np.random.default_rng(seed)
        r50 = float(dilate)  # here: the half-light radius itself
        gal = galsim.Exponential(half_light_radius=r50).shear(
            q=float(rng.uniform(0.3, 1.0)), beta=float(rng.uniform(0, np.pi)) * galsim.radians
        )
    else:
        gal = _CAT.makeGalaxy(
            int(gidx), gal_type="real" if kind == "hst" else "parametric", noise_pad_size=0
        ).dilate(float(dilate))
    method = "no_pixel" if kind == "hst" else "auto"
    im = galsim.Convolve(gal, galsim.Gaussian(fwhm=psf_fwhm)).drawImage(
        nx=STAMP_PIXELS, ny=STAMP_PIXELS, scale=scale, method=method
    )
    # GalSim's array: row = +y, column = +x. We call +x east and +y north; a galaxy's
    # handedness on the sky is arbitrary, so no flip is needed.
    return im.array.astype(np.float32)


def _draw_chunk(rows: list[tuple]) -> list[tuple[int, np.ndarray, np.ndarray, str]]:
    import warnings

    import galsim

    out = []
    big = (galsim.errors.GalSimFFTSizeWarning, galsim.errors.GalSimFFTSizeError)
    with warnings.catch_warnings():
        # a profile needing a huge Fourier grid is an error here, not a memory blow-up
        warnings.simplefilter("error", galsim.errors.GalSimFFTSizeWarning)
        for hi, gidx, dilate, r50, scale, psf, viable, seed in rows:
            try:
                a = _draw_one(gidx, dilate, scale, psf, "hst", seed)
            except big:
                a = _draw_one(gidx, r50, scale, psf, "sersic_size", seed)
            src = "fit" if viable else "size"
            try:
                b = _draw_one(gidx, dilate, scale, psf, "sersic", seed) if viable else None
            except big:
                b, src = None, "size"
            if b is None:
                b = _draw_one(gidx, r50, scale, psf, "sersic_size", seed)
            out.append((hi, a, b, src))
    return out


def _scale_to_peak(a: np.ndarray) -> tuple[np.ndarray, float, float]:
    peak = float(np.max(a))
    peak = peak if peak > 0 else 1.0
    s = (a / peak).astype(np.float16)
    return s, peak, float(s.astype(np.float64).sum())


# ----------------------------------------------------------------------------- rotation
def best_angles(
    stamp: np.ndarray,
    scale: float,
    dx: np.ndarray,
    dy: np.ndarray,
    rng: np.random.Generator,
    n_angles: int = N_ANGLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn a galaxy so that each offset falls on the most light.

    Parameters
    ----------
    stamp : numpy.ndarray
        (N, N) image, row = north, column = east, centred on the galaxy.
    scale : float
        Size of a stamp pixel on the sky, for these objects [arcsec].
    dx, dy : numpy.ndarray
        East and north offsets of the objects from the galaxy centre [arcsec].
    rng : numpy.random.Generator
        Breaks ties: the angle grid starts at a random angle for each object.
    n_angles : int, default 72

    Returns
    -------
    angle : numpy.ndarray
        Counter-clockwise turn of the galaxy (east toward north) [degrees, 0-360].
    fit : numpy.ndarray
        Light at the offset after turning, relative to the stamp's maximum (0-1).
    """
    from scipy.ndimage import map_coordinates

    n = stamp.shape[0]
    c = (n - 1) / 2.0
    s = stamp.astype(np.float64)
    smax = float(np.max(s)) if float(np.max(s)) > 0 else 1.0
    start = rng.uniform(0, 2 * np.pi / n_angles, size=len(dx))
    th = start[:, None] + np.arange(n_angles)[None, :] * (2 * np.pi / n_angles)
    # the galaxy turned by th has, at offset (dx, dy), the light the unturned galaxy has at
    # the offset turned by -th
    ct, st = np.cos(th), np.sin(th)
    x = (ct * dx[:, None] + st * dy[:, None]) / scale + c
    y = (-st * dx[:, None] + ct * dy[:, None]) / scale + c
    v = map_coordinates(s, [y.ravel(), x.ravel()], order=1, mode="constant", cval=0.0)
    v = v.reshape(th.shape)
    k = np.argmax(v, axis=1)
    i = np.arange(len(dx))
    return np.degrees(th[i, k]) % 360.0, np.clip(v[i, k] / smax, 0.0, 1.0)


# ----------------------------------------------------------------------------- driver
def _read_heads(ddir: Path, classes: list[str] | None, prefix: str) -> pd.DataFrame:
    cols = [
        "SNID",
        "RA",
        "DEC",
        "HOSTGAL_RA",
        "HOSTGAL_DEC",
        "HOSTGAL_OBJID",
        "HOSTGAL_MAG_i",
        "HOSTGAL_ZTRUE_LIB",
        "SIM_REDSHIFT_CMB",
    ]
    frames = []
    for mdir in sorted(
        p for p in ddir.iterdir() if p.is_dir() and p.name.startswith(prefix + "_")
    ):
        cname = mdir.name[len(prefix) + 1 :]
        if classes and cname not in classes:
            continue
        for stem in chunk_stems(mdir):
            f = mdir / "parquet" / f"{stem}_HEAD.parquet"
            if f.exists():
                d = pd.read_parquet(f, columns=cols)
            else:
                from astropy.table import Table

                d = Table.read(mdir / f"{stem}_HEAD.FITS.gz").to_pandas()[cols]
                d["SNID"] = d["SNID"].astype(str).str.strip()
            d.insert(0, "CLASS", cname)
            frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no HEAD files found in {ddir}")
    return pd.concat(frames, ignore_index=True)


def add_host_images(
    dataset: Path,
    classes: list[str] | None = None,
    jobs: int = 1,
    seed: int = 1,
    overwrite: bool = False,
    log: Callable[[str], object] = print,
) -> dict:
    """Add host-galaxy stamps and per-object image settings to an existing dataset.

    Parameters
    ----------
    dataset : Path
        Dataset folder (holds ``A_DATASET.json``).
    classes : list of str, optional
        Only these classes (default: all). Running again with other classes replaces the
        files: pass every class you want.
    jobs : int, default 1
        Worker processes for drawing stamps.
    seed : int, default 1
        Seed for look-alike Sersic shapes and the rotation tie-breaks.
    overwrite : bool, default False
        Replace an existing ``HOSTIMG`` folder.
    log : callable, default print

    Returns
    -------
    dict
        Counts and timings (also written to ``HOSTIMG/HOSTIMG.json``).
    """
    t0 = time.time()
    ddir = Path(dataset)
    meta_file = ddir / "A_DATASET.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"{ddir} is not an elynx dataset (no A_DATASET.json)")
    meta = json.loads(meta_file.read_text())
    out_dir = ddir / "HOSTIMG"
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
    cfg = meta.get("config") or meta["fingerprint"]
    cosmo = FlatLambdaCDM(H0=cfg["cosmology"]["H0"], Om0=cfg["cosmology"]["Om0"])

    obj = _read_heads(ddir, classes, meta["genversion"])
    log(f"  {len(obj)} objects in {obj.CLASS.nunique()} classes")
    has_host = obj.HOSTGAL_OBJID.to_numpy() >= 0
    ids = np.unique(obj.HOSTGAL_OBJID.to_numpy()[has_host].astype(np.int64))
    lib = read_library(cfg["hosts"])[
        ["id", "ra", "dec", "flux_radius", "lp_zpdf"] + list(HOST_SED_BANDS)
    ]
    lib = lib.set_index("id").loc[ids].reset_index()
    gdir = galsim_dir()
    gal = galsim_table(gdir)
    m = match_hosts(lib, gal)
    hosts = pd.concat([lib.rename(columns={"id": "HOSTGAL_OBJID"}), m], axis=1)
    hosts.insert(0, "HOST_INDEX", np.arange(len(hosts)))
    scale = np.clip(
        hosts.HST_R50.to_numpy() * STAMP_HALF_WIDTH_HLR * 2 / STAMP_PIXELS,
        MIN_PIXEL_SCALE,
        MAX_PIXEL_SCALE,
    )
    hosts["PIXEL_SCALE_ARCSEC"] = scale
    hosts["REF_PSF_FWHM_ARCSEC"] = np.maximum(REF_PSF_FWHM, 2.5 * scale)
    n_exact = int((hosts.MATCH == "exact").sum())
    log(
        f"  {len(hosts)} host galaxies: {n_exact} in the HST sample, "
        f"{len(hosts) - n_exact} with a look-alike"
    )

    # ---- draw stamps
    tmp = ddir / "HOSTIMG.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    shape = (len(hosts), STAMP_PIXELS, STAMP_PIXELS)
    st_h = np.lib.format.open_memmap(tmp / "stamps_hst.npy", "w+", np.float16, shape)
    st_s = np.lib.format.open_memmap(tmp / "stamps_sersic.npy", "w+", np.float16, shape)
    rows = [
        (
            int(i),
            int(g),
            float(dl),
            float(r),
            float(s),
            float(p),
            bool(v),
            int(seed * 1_000_003 + h),
        )
        for i, g, dl, r, s, p, v, h in zip(
            hosts.HOST_INDEX,
            hosts.GALSIM_INDEX,
            hosts.DILATE,
            hosts.HST_R50,
            scale,
            hosts.REF_PSF_FWHM_ARCSEC,
            gal.viable.to_numpy()[hosts.GALSIM_INDEX.to_numpy()],
            hosts.HOSTGAL_OBJID,
            strict=True,
        )
    ]
    chunks = [rows[i : i + 200] for i in range(0, len(rows), 200)]
    peak_h = np.zeros(len(hosts))
    sum_h, sum_s = np.zeros(len(hosts)), np.zeros(len(hosts))
    src = np.empty(len(hosts), dtype=object)
    done = 0
    with get_context("spawn").Pool(max(1, jobs), _init_worker, (str(gdir),)) as pool:
        for res in pool.imap_unordered(_draw_chunk, chunks):
            for h_i, a, b, s_src in res:
                st_h[h_i], peak_h[h_i], sum_h[h_i] = _scale_to_peak(a)
                st_s[h_i], _, sum_s[h_i] = _scale_to_peak(b)
                src[h_i] = s_src
            done += len(res)
            if done % 10000 < len(res):
                log(f"  stamps: {done}/{len(hosts)} ({time.time() - t0:.0f} s)")
    hosts["STAMP_SUM_HST"] = sum_h
    hosts["STAMP_SUM_SERSIC"] = sum_s
    hosts["SERSIC_FROM"] = src.astype(str)

    # ---- per object: size scale, magnitude shift, rotation
    hix = pd.Series(hosts.HOST_INDEX.to_numpy(), index=hosts.HOSTGAL_OBJID.to_numpy())
    obj["HOST_INDEX"] = np.where(
        has_host, hix.reindex(obj.HOSTGAL_OBJID.to_numpy()).fillna(-1), -1
    )
    obj["HOST_INDEX"] = obj["HOST_INDEX"].astype(np.int64)
    zl = np.clip(obj.HOSTGAL_ZTRUE_LIB.to_numpy(), 1e-4, None)
    zo = np.clip(obj.SIM_REDSHIFT_CMB.to_numpy(), 1e-4, None)
    k = cosmo.angular_diameter_distance(zl).value / cosmo.angular_diameter_distance(zo).value
    obj["SCALE"] = np.where(has_host, k, np.nan)
    hi = obj.HOST_INDEX.to_numpy()
    lib_i = np.where(hi >= 0, hosts.hsc_i_mag_auto.to_numpy()[np.clip(hi, 0, None)], np.nan)
    obj["DMAG"] = np.where(has_host, obj.HOSTGAL_MAG_i.to_numpy() - lib_i, np.nan)
    dec0 = np.radians(obj.HOSTGAL_DEC.to_numpy())
    dra = ((obj.RA.to_numpy() - obj.HOSTGAL_RA.to_numpy() + 180.0) % 360.0) - 180.0
    obj["OFFSET_EAST"] = np.where(has_host, dra * np.cos(dec0) * 3600.0, np.nan)
    obj["OFFSET_NORTH"] = np.where(
        has_host, (obj.DEC.to_numpy() - obj.HOSTGAL_DEC.to_numpy()) * 3600.0, np.nan
    )
    ang = np.full(len(obj), np.nan)
    fit_h, fit_s = np.full(len(obj), np.nan), np.full(len(obj), np.nan)
    rng = np.random.default_rng(seed)
    order = np.argsort(hi, kind="stable")
    bounds = np.flatnonzero(np.diff(hi[order])) + 1
    for grp in np.split(order, bounds):
        h = hi[grp[0]]
        if h < 0:
            continue
        sc = scale[h] * obj.SCALE.to_numpy()[grp]
        dx, dy = obj.OFFSET_EAST.to_numpy()[grp], obj.OFFSET_NORTH.to_numpy()[grp]
        # one call per object scale (scales differ slightly per object), done in pixels
        a, f = best_angles(np.asarray(st_h[h]), 1.0, dx / sc, dy / sc, rng)
        ang[grp], fit_h[grp] = a, f
        # light of the smooth model at the same angle
        _, fs = _light_at(np.asarray(st_s[h]), dx / sc, dy / sc, np.radians(a))
        fit_s[grp] = fs
    obj["ANGLE_DEG"], obj["FIT_HST"], obj["FIT_SERSIC"] = ang, fit_h, fit_s
    keep = [
        "CLASS",
        "SNID",
        "HOST_INDEX",
        "SCALE",
        "DMAG",
        "OFFSET_EAST",
        "OFFSET_NORTH",
        "ANGLE_DEG",
        "FIT_HST",
        "FIT_SERSIC",
    ]
    obj[keep].to_parquet(tmp / "objects.parquet", index=False)
    hosts.to_parquet(tmp / "hosts.parquet", index=False)
    st_h.flush()
    st_s.flush()
    del st_h, st_s

    summary = {
        "version": VERSION,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "classes": sorted(obj.CLASS.unique().tolist()),
        "n_objects": int(len(obj)),
        "n_objects_with_host": int(has_host.sum()),
        "n_hosts": int(len(hosts)),
        "n_exact": n_exact,
        "objects_exact": float((hosts.MATCH.to_numpy()[hi[hi >= 0]] == "exact").mean()),
        "stamp_pixels": STAMP_PIXELS,
        "stamp_half_width_hlr": STAMP_HALF_WIDTH_HLR,
        "pixel_scale_range_arcsec": [MIN_PIXEL_SCALE, MAX_PIXEL_SCALE],
        "ref_psf_fwhm_arcsec": REF_PSF_FWHM,
        "match_radius_arcsec": MATCH_RADIUS,
        "sed_bands": HOST_SED_BANDS,
        "seed": seed,
        "galsim_sample": "COSMOS 25.2 (F814W < 25.2)",
        "median_fit_hst": float(np.nanmedian(fit_h)),
        "median_fit_sersic": float(np.nanmedian(fit_s)),
        "seconds": round(time.time() - t0, 1),
    }
    (tmp / "HOSTIMG.json").write_text(json.dumps(summary, indent=1))
    (tmp / "README").write_text(README)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)
    meta.setdefault("host_images", []).append(
        {k: summary[k] for k in ("version", "made", "n_hosts", "n_objects", "seed")}
    )
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    with open(ddir / "A_HISTORY.TXT", "a") as fh:
        fh.write(
            f"{summary['made']} add-host-images: {summary['n_hosts']} hosts, "
            f"{summary['n_objects']} objects (HOSTIMG/, version {VERSION})\n"
        )
    log(
        f"  done in {summary['seconds']:.0f} s; median light at the object: "
        f"{summary['median_fit_hst']:.2f} (HST), {summary['median_fit_sersic']:.2f} (smooth)"
    )
    recipe.record_done(
        ddir,
        "host_images",
        {"classes": classes, "seed": seed, "overwrite": overwrite, "version": VERSION},
        log=log,
    )
    return summary


def _light_at(stamp: np.ndarray, dx: np.ndarray, dy: np.ndarray, th: np.ndarray):
    from scipy.ndimage import map_coordinates

    s = stamp.astype(np.float64)
    c = (s.shape[0] - 1) / 2.0
    ct, st = np.cos(th), np.sin(th)
    x = ct * dx + st * dy + c
    y = -st * dx + ct * dy + c
    v = map_coordinates(s, [y, x], order=1, mode="constant", cval=0.0)
    smax = float(np.max(s))
    return v, np.clip(v / (smax if smax > 0 else 1.0), 0.0, 1.0)


README = """HOSTIMG: host-galaxy pictures for this dataset (made by `elynx add-host-images`)

hosts.parquet     one row per host galaxy. HOST_INDEX is its row in the stamp files.
                  HOSTGAL_OBJID (COSMOS2020 id), ra/dec, flux_radius, lp_zpdf and the u..Ks
                  magnitudes of the host library galaxy (before the shift to the object's
                  redshift); GALSIM_INDEX (row of the GalSim COSMOS 25.2 sample used for the
                  picture), MATCH (exact = the galaxy itself; lookalike = the HST galaxy most
                  like it in magnitude, size and redshift), DILATE, HST_R50 [arcsec],
                  PIXEL_SCALE_ARCSEC and REF_PSF_FWHM_ARCSEC of the stamps (at the library
                  redshift), STAMP_SUM_* (sum of the stored stamp pixels) and SERSIC_FROM
                  (fit = GalSim's bulge+disk fit; size = a plain disk of the right size).
objects.parquet   one row per object: CLASS, SNID, HOST_INDEX (-1 = no host), SCALE (size
                  factor from the library redshift to the object's), DMAG (magnitude shift
                  from the library to the object), OFFSET_EAST/OFFSET_NORTH [arcsec] (object
                  minus host centre, from the stored HOSTGAL_RA/DEC), ANGLE_DEG (turn of the
                  picture, east toward north), FIT_HST/FIT_SERSIC (light at the object
                  relative to the galaxy's brightest point).
stamps_hst.npy    float16 (n_hosts, 128, 128) HST pictures; maximum scaled to 1.
stamps_sersic.npy the smooth models, same layout.
                  Rows grow to the north, columns to the east. A stamp pixel is
                  PIXEL_SCALE_ARCSEC * SCALE arcsec for a given object.
HOSTIMG.json      settings and counts.

No stored value of the dataset was changed. Draw survey images with elynx_data.host_images.
"""
