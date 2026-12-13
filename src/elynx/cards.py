"""Survey cards: what each simulated survey *is*, as plain files a training package can read.

A card holds only facts that any survey would publish: filter response curves, depth, PSF width,
pixel scale, exposure times, telescope size, and so on. A model that reads these facts (instead of
a learned survey ID) can be tried on a survey it has never seen.

Each card is two files, named by the survey label used in the datasets (``LSST``, ``ZTF``, ...):

* ``<LABEL>.yaml``: survey and per-band facts, with units, how each value was found, and the elynx
  version.
* ``<LABEL>.curves.csv``: the response curves (columns ``band, wavelength_A, throughput``).

Values are measured from the survey exactly as elynx simulates it (``build_survey``), using the
same formulas as the PHOT columns (:func:`elynx.simulate.obs_noise_columns`). Hand-entered facts
(telescope size, ground or space) are in ``SURVEY_FACTS`` with their sources.

Command line: ``elynx survey-cards [--survey rubin ztf ...] [--out DIR]``.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from elynx.surveys.base import SurveySetup

CARD_FORMAT = 1
SURVEYS = [
    "rubin",
    "ztf",
    "ps1",
    "roman",
    "euclid",
    "decam",
    "jwst",
    "swift",
    "atlas",
    "skymapper",
    "blackgem",
]
FLUXCAL_ZP = 31.4  # flux [nJy] = 10 ** (-0.4 * (AB mag - 31.4))
GAUSS_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))

# Facts that the simulation does not need, so they are not in the survey configs. Effective
# aperture = diameter of a
# circle with the light-collecting area.
SURVEY_FACTS = {
    "LSST": {
        "telescope": "Simonyi Survey Telescope (Rubin Observatory)",
        "site": "ground",
        "aperture_m": 6.42,
        "source": "Ivezic et al. 2019 (ApJ 873, 111): 6.42 m effective aperture",
    },
    "ZTF": {
        "telescope": "Samuel Oschin 48-inch Schmidt (Palomar)",
        "site": "ground",
        "aperture_m": 1.22,
        "source": "Bellm et al. 2019 (PASP 131, 018002)",
    },
    "PS1": {
        "telescope": "Pan-STARRS1 (Haleakala)",
        "site": "ground",
        "aperture_m": 1.8,
        "source": "Chambers et al. 2016 (arXiv:1612.05560)",
    },
    "ROMAN": {
        "telescope": "Nancy Grace Roman Space Telescope, Wide Field Instrument",
        "site": "space",
        "aperture_m": 2.36,
        "source": "Spergel et al. 2015 (arXiv:1503.03757)",
    },
    "EUCLID": {
        "telescope": "Euclid (VIS and NISP)",
        "site": "space",
        "aperture_m": 1.2,
        "source": "Euclid Collaboration: Mellier et al. 2024 (arXiv:2405.13491)",
    },
    "DECAM": {
        "telescope": "Victor M. Blanco 4-m (CTIO), Dark Energy Camera",
        "site": "ground",
        "aperture_m": 4.0,
        "source": "Flaugher et al. 2015 (AJ 150, 150)",
    },
    "JWST": {
        "telescope": "James Webb Space Telescope, NIRCam",
        "site": "space",
        "aperture_m": 6.5,
        "source": "Gardner et al. 2023 (PASP 135, 068001)",
    },
    "SWIFT": {
        "telescope": "Neil Gehrels Swift Observatory, UVOT",
        "site": "space",
        "aperture_m": 0.30,
        "source": "Roming et al. 2005 (SSRv 120, 95); Breeveld et al. 2010, 2011",
    },
    "ATLAS": {
        "telescope": "ATLAS 0.5 m Schmidt units (Haleakala and Mauna Loa)",
        "site": "ground",
        "aperture_m": 0.42,  # 0.14 m^2 effective collecting area, including vignetting
        "source": "Tonry et al. 2018 (PASP 130, 064505): 0.14 m^2 effective area",
    },
    "BLACKGEM": {
        "telescope": "BlackGEM, three 0.65 m telescopes (La Silla Observatory)",
        "site": "ground",
        "aperture_m": 0.60,  # optical aperture: the pupil is on the secondary mirror
        "source": "Groot et al. 2024 (PASP 136, 115003)",
    },
    "SKYMAPPER": {
        "telescope": "SkyMapper 1.35 m (Siding Spring Observatory)",
        "site": "ground",
        "aperture_m": 1.35,
        "source": "Keller et al. 2007 (PASA 24, 1); Onken et al. 2024 (arXiv:2402.02015)",
    },
}


# Whether each real survey's curves include the atmosphere (issue #55): (included, explanation).
# None: a space survey, where there is none.
CURVE_ATMOSPHERE = {
    "LSST": (
        True,
        "the Rubin total-throughput curves include the standard atmosphere at airmass 1.2",
    ),
    "ZTF": (
        False,
        "the ZTF curves (sncosmo ztfg/ztfr/ztfi) are the filter and camera only, "
        "with no atmosphere",
    ),
    "PS1": (
        True,
        "the Pan-STARRS1 curves (Tonry et al. 2012) include the atmosphere at airmass 1.2",
    ),
    "DECAM": (
        True,
        "the DECam curves (SVO CTIO/DECam) are the total transmission: "
        "filter, instrument and atmosphere",
    ),
    "ATLAS": (
        True,
        "the ATLAS curves (SVO Misc/Atlas) are the total transmission: filter, optics, "
        "detector and atmosphere",
    ),
    "BLACKGEM": (
        True,
        "the BlackGEM curves (Groot et al. 2024, Table 5) are the whole system from the top of "
        "the atmosphere at zenith: atmosphere, mirrors, lenses, filter and detector",
    ),
    "SKYMAPPER": (
        True,
        "the SkyMapper curves (SVO, from Bessell et al. 2011) include the filter, CCD and "
        "atmosphere (SVO states this for g; all six come from the same source)",
    ),
    "ROMAN": (None, "space telescope: no atmosphere"),
    "EUCLID": (None, "space telescope: no atmosphere"),
    "JWST": (None, "space telescope: no atmosphere"),
    "SWIFT": (None, "space telescope: no atmosphere"),
}


def _atmosphere_info(label: str, s) -> tuple[bool | dict | None, list[str]]:
    """``curves.includes_atmosphere`` and the card's notes about the atmosphere."""
    if not s.meta.get("made_up"):
        inc, why = CURVE_ATMOSPHERE.get(label, (None, "not recorded"))
        notes = [f"Atmosphere: {why}."]
        if inc is False:
            notes.append(
                "So its curves are higher than the light that reaches the camera, most of all "
                "in the blue (below 4000 A) and at the oxygen band near 7600 A; keep this in mind "
                "when comparing its curves with other ground surveys."
            )
        return inc, notes
    cfg = s.meta.get("config", {})
    setup = s.meta.get("band_setup", {})
    if cfg.get("site", "ground") != "ground":
        return None, ["Atmosphere: space telescope: no atmosphere."]
    per_band = {b: v.get("atmosphere", "none") for b, v in setup.items()}
    atm = cfg.get("atmosphere")
    if isinstance(atm, dict):
        added = [b for b, v in per_band.items() if v == "added"]
        notes = [
            f"Atmosphere: the curves include an atmosphere at airmass {atm.get('airmass')} with "
            f"{atm.get('pwv_mm')} mm of water vapour (Rubin standard atmosphere in the optical, "
            "Gemini ATRAN for Cerro Pachon in the infrared), fixed for the whole survey."
        ]
        kept = [b for b, v in per_band.items() if v == "in the curve"]
        if kept:
            notes.append(
                f"Bands {', '.join(kept)} use real filter curves that already include an "
                "atmosphere, so it was not added again."
            )
        if kept:
            return {b: v != "none" for b, v in per_band.items()}, notes
        return bool(added), notes
    kept = [b for b, v in per_band.items() if v == "in the curve"]
    notes = [
        "Atmosphere: none added (this survey was made before atmospheres were added to made-up "
        "surveys, issue #55); the curves are used as they are."
    ]
    if kept:
        notes.append(f"Bands {', '.join(kept)} use real filter curves that include an atmosphere.")
        return {b: b in kept for b in per_band}, notes
    return False, notes


# Curves stored as something other than a 0-1 throughput: (divide by, note for the card).
CURVE_SCALE = {
    "ROMAN": (
        np.pi * (2.36 / 2) ** 2,
        "file gives effective area [m^2]; divided by the full 2.36 m mirror area (4.37 m^2)",
    ),
    "SWIFT": (
        np.pi * (30.0 / 2) ** 2,
        "file gives effective area [cm^2]; divided by the full 30 cm mirror area (707 cm^2)",
    ),
}


# Curves scaled to a peak of 1 by their source, so their heights are not real throughputs.
CURVE_NORMALIZED = {
    "SKYMAPPER": (
        "normalized to a peak of 1 by their source (SVO, Bessell et al. 2011), so their "
        "heights are not real throughputs: compare shapes only"
    ),
}


def _pixel_scales(s) -> dict:
    """Pixel scale [arcsec] that PSF_SIG1 and SKY_SIG are measured in, per band."""
    bands = list(s.passbands.filters)
    if "pixel_scale" in s.meta:  # per band (made-up surveys)
        return {b: float(s.meta["pixel_scale"][b]) for b in bands}
    if s.name.upper() == "EUCLID":
        from elynx.surveys.euclid import DEFAULTS

        return {b: float(DEFAULTS["pixel_scale"][b]) for b in bands}
    return {b: float(s.obstable.survey_values["pixel_scale"]) for b in bands}


def _madeup_facts(s) -> dict:
    """The hand-entered facts of a real survey, taken from a made-up survey's configuration."""
    cfg = s.meta.get("config", {})
    out = {
        "telescope": "made-up survey (elynx builder: custom)",
        "site": cfg.get("site", "ground"),
        "aperture_m": float(cfg.get("aperture_m", 1.0)),
        "source": "made up; see the made_up section",
        "made_up": True,
    }
    out["made_up_info"] = {
        k: cfg[k]
        for k in (
            "set",
            "recipe",
            "recipe_seed",
            "index",
            "obstruction",
            "coverage",
            "cadence_seed",
        )
        if k in cfg
    }
    out["made_up_info"]["depth"] = {
        b: ("given" if v["depth_given"] else "computed from the telescope")
        for b, v in s.meta.get("band_setup", {}).items()
    }
    return out


def _depth_5sigma(s, idx) -> np.ndarray:
    """Flux [nJy] with S/N = 5 for each observation, from the survey's own noise model.

    No random numbers are used.
    """
    rng = np.random.default_rng(0)
    f = np.full(len(idx), 1.0)
    for _ in range(60):  # f = 5 * err(f) converges because err grows more slowly than f
        _, err = s.noise_model.apply_noise(f, obs_table=s.obstable, indices=idx, rng=rng)
        new = 5.0 * np.asarray(err, float)
        if np.allclose(new, f, rtol=1e-6):
            break
        f = new
    return f


def _q(x, qs=(10, 50, 90)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in qs}


def _curve(pb) -> np.ndarray:
    """Response curve as loaded (not normalised), on at most 2000 points."""
    tab = np.asarray(pb.transmission_table, float)
    tab = tab[np.argsort(tab[:, 0])]
    if len(tab) > 2000:
        w = np.linspace(tab[0, 0], tab[-1, 0], 2000)
        tab = np.column_stack([w, np.interp(w, tab[:, 0], tab[:, 1])])
    return tab


def build_card(
    name: str, n_sample: int = 20000, seed: int = 0, survey: SurveySetup | None = None
) -> tuple[dict, dict]:
    """Build the survey card of one survey.

    Parameters
    ----------
    name : str
        Survey configuration name.
    n_sample : int, default 20000
        Observations sampled for the per-band medians and percentiles.
    seed : int, default 0
    survey : SurveySetup, optional
        The survey, if it is already built (otherwise ``build_survey(name)``).

    Returns
    -------
    card : dict
        The card, as written to YAML.
    curves : dict of str to numpy.ndarray
        Band -> [n, 2] array: wavelength [Angstrom] and throughput.
    """
    import elynx
    from elynx.simulate import obs_noise_columns
    from elynx.surveys import build_survey

    s = survey if survey is not None else build_survey(name)
    label = s.name.upper()
    filt = s.filters
    fu = s.meta.get("followup") if s.kind == "followup" else None
    bands = [b for b in s.passbands.filters if np.any(filt == b)]
    if fu:
        # observed bands only (the others are TRUEGRID-only)
        bands = [b for b in bands if b in fu["filters"]]
    pix = _pixel_scales(s)
    sat = getattr(s.obstable, "_saturation_njy", {}) or {}
    rng = np.random.default_rng(seed)
    t = s.times
    band_cards, curves = {}, {}
    for b in bands:
        rows = np.flatnonzero(filt == b)
        idx = np.sort(rng.choice(rows, min(n_sample, len(rows)), replace=False))
        nc = obs_noise_columns(s, idx)
        f5 = _depth_5sigma(s, idx)
        zp_njy = 10.0 ** (-0.4 * (nc["ZEROPT"] - FLUXCAL_ZP))
        fwhm = nc["PSF_SIG1"] * GAUSS_SIGMA_TO_FWHM * pix[b]
        sky_area = nc["SKY_SIG"] * zp_njy / pix[b]
        curves[b] = _curve(s.passbands[b])
        if label in CURVE_SCALE:
            curves[b][:, 1] /= CURVE_SCALE[label][0]
        sat_mag = (
            FLUXCAL_ZP - 2.5 * np.log10(sat[b])
            if b in sat and np.isfinite(sat[b]) and sat[b] > 0
            else None
        )
        band_cards[b] = {
            "depth_5sigma_mag": _q(FLUXCAL_ZP - 2.5 * np.log10(f5)),
            "psf_fwhm_arcsec": _q(fwhm),
            "sky_noise_njy_per_arcsec": _q(sky_area),
            "zeropoint_mag_per_electron": _q(nc["ZEROPT"]),
            "exposure_s": _q(nc["EXPTIME"]),
            "saturation_mag": None if sat_mag is None else round(float(sat_mag), 3),
            "pixel_scale_arcsec": pix[b],
        }
        if not fu:
            band_cards[b]["n_visits"] = int(len(rows))
    dec = s.obstable["dec"].to_numpy(float) if not s.location_free else None
    includes_atm, notes = _atmosphere_info(label, s)
    if label in CURVE_SCALE:
        notes.append(f"Curves: {CURVE_SCALE[label][1]}.")
    if label in CURVE_NORMALIZED:
        notes.append(f"Curves: {CURVE_NORMALIZED[label]}.")
    card = {
        "card_format": CARD_FORMAT,
        "survey": label,
        "made_by": f"elynx {elynx.__version__} (elynx survey-cards)",
        "made": datetime.date.today().isoformat(),
        "config": name,
        **(_madeup_facts(s) if s.meta.get("made_up") else SURVEY_FACTS.get(label, {})),
        "kind": s.kind,
        "detector": {
            k: (float(s.obstable.survey_values[k]) if k in s.obstable.survey_values else None)
            for k in ("read_noise", "dark_current", "gain")
        },
        "cadence": (
            {
                "followup_of": fu["trigger_survey"],
                "days_after_trigger": fu["delays_days"],
                "jitter_days": fu["jitter_days"],
                "fraction_followed": fu["fraction"],
                **(
                    {"selection": fu["select"], "schedule": fu["schedule"]}
                    if "select" in fu
                    else {}
                ),
            }
            if fu
            else {
                "time_span_days": round(float(t.max() - t.min()), 1),
                "n_visits": int(len(t)),
                "location_free": bool(s.location_free),
            }
        ),
        "footprint": {
            "dec_min": None if dec is None else round(float(np.nanmin(dec)), 2),
            "dec_max": None if dec is None else round(float(np.nanmax(dec)), 2),
        },
        "curves": {
            "file": f"{label}.curves.csv",
            "kind": "photon-counting system throughput, as used by the simulator",
            "units": "wavelength_A: Angstrom; throughput: 0-1",
            **({"conversion": CURVE_SCALE[label][1]} if label in CURVE_SCALE else {}),
            "includes_atmosphere": includes_atm,
        },
        "units": {
            "depth_5sigma_mag": (
                "AB mag of a point source with S/N = 5 in one visit (simulator noise model)"
            ),
            "psf_fwhm_arcsec": (
                "PSF full width at half maximum [arcsec] (Gaussian with the same effective area)"
            ),
            "sky_noise_njy_per_arcsec": "sky noise [nJy] summed over 1 square arcsecond",
            "zeropoint_mag_per_electron": "AB mag giving 1 electron in the exposure",
            "exposure_s": "exposure time [s]",
            "saturation_mag": "AB mag above which a point source saturates (null: not simulated)",
            "pixel_scale_arcsec": (
                "pixel size [arcsec] that PHOT PSF_SIG1 and SKY_SIG are measured in"
            ),
            "percentiles": "p10, p50, p90 over the survey's visits in that band",
        },
        "bands": band_cards,
        "notes": notes,
    }
    return card, curves


def write_card(card: dict, curves: dict, out_dir: str | Path) -> list[Path]:
    """Write a card as ``<SURVEY>.yaml`` and ``<SURVEY>.curves.csv``.

    Parameters
    ----------
    card : dict
    curves : dict of str to numpy.ndarray
    out_dir : str or Path
        Made if needed.

    Returns
    -------
    list of Path
        The two files.
    """
    import yaml

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = card["survey"]
    y = out_dir / f"{label}.yaml"
    y.write_text(yaml.safe_dump(card, sort_keys=False, width=120))
    c = out_dir / f"{label}.curves.csv"
    with open(c, "w") as fh:
        fh.write("band,wavelength_A,throughput\n")
        for b, tab in curves.items():
            for w, v in tab:
                fh.write(f"{b},{w:.2f},{v:.6g}\n")
    return [y, c]


def write_cards(
    names: Iterable[str] | None = None,
    out_dir: str | Path | None = None,
    log: Callable[[str], object] = print,
) -> list[Path]:
    """Build and write the cards of some surveys (``elynx survey-cards``).

    Parameters
    ----------
    names : list of str, optional
        Survey configuration names (default: every survey).
    out_dir : str or Path, optional
        Default: elynx_data's ``cards`` folder.
    log : callable, default print

    Returns
    -------
    list of Path
        The files written.
    """
    from elynx import PROJECT_ROOT

    out_dir = (
        Path(out_dir)
        if out_dir
        else PROJECT_ROOT / "packages" / "elynx_data" / "src" / "elynx_data" / "cards"
    )
    files = []
    for n in names or SURVEYS:
        card, curves = build_card(n)
        files += write_card(card, curves, out_dir)
        log(f"  {card['survey']}: {len(card['bands'])} bands -> {out_dir}")
    return files
