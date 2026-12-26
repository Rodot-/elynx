"""Host spectra from LePhare's BC03 best fits (issue #115).

The real templates are not needed: two fake templates in LePhare's ASCII ``.ised`` layout, a
template list and two dust laws are written to a temporary folder.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM

from elynx import hostsed
from elynx import hostsed_lephare as hl

AGES = np.array([0.0, 1e8, 1e9, 1e10])
WAVE = np.geomspace(91.0, 1e6, 4000)
MSTAR = np.array([0.0, 0.9, 0.7, 0.5])


def _ised(path, blue: bool) -> None:
    """One fake template: a power law (blue: rising to the UV), brighter when younger."""
    lines = [f" {len(AGES)} " + " ".join(f"{a:.6g}" for a in AGES), " 1 2 3"]
    lines += ["Padova (1994) + S. Charlot (1997). X=0.70, Y=0.28, Z=0.02"] * 3
    lines.append(f" {len(WAVE)} " + " ".join(f"{w:.8g}" for w in WAVE))
    slope = -2.0 if blue else 1.0
    for a in AGES:
        f = 1e-5 * (WAVE / 5000.0) ** slope / (1.0 + a / 1e9)
        lines.append(f" {len(WAVE)} " + " ".join(f"{x:.8g}" for x in f))
        lines.append(" 2 0 0")
    lines.append(f" {len(AGES)} " + " ".join("1" for _ in AGES))  # bolometric
    lines.append(f" {len(AGES)} " + " ".join(f"{m:.3g}" for m in MSTAR))  # mass in stars
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def fake_lephare(tmp_path, monkeypatch):
    """Two templates (1: blue, 2: red), the list file and two dust laws."""
    names = ["blue_dust00.ised_ASCII", "red_dust00.ised_ASCII"]
    _ised(tmp_path / names[0], blue=True)
    _ised(tmp_path / names[1], blue=False)
    (tmp_path / hl.LIST_FILE).write_text("".join(f"BC03_CHAB/{n}   BC03\n" for n in names))
    w = np.geomspace(100.0, 1e6, 500)
    np.savetxt(tmp_path / hl.LAW_FILES[0], np.c_[w, 4000.0 / w])
    np.savetxt(tmp_path / hl.LAW_FILES[1], np.c_[w, 8000.0 / w])
    monkeypatch.setattr(hl, "data_dir", lambda: tmp_path)
    for f in (hl.load_template, hl.dust_curve, hl._rest_fnu_cached):
        f.cache_clear()
    yield tmp_path
    for f in (hl.load_template, hl.dust_curve, hl._rest_fnu_cached):
        f.cache_clear()


def test_reads_templates(fake_lephare):
    ages, wave, flam, mstar = hl.load_template(1)
    assert np.allclose(ages, AGES) and np.allclose(wave, WAVE, rtol=1e-7)
    assert flam.shape == (len(AGES), len(WAVE))
    assert np.allclose(mstar, MSTAR)
    assert hl.stellar_mass(1, 1e9) == pytest.approx(0.7)
    assert hl.model_files() == ["blue_dust00.ised_ASCII", "red_dust00.ised_ASCII"]


def test_continuum_age_and_dust(fake_lephare):
    """Ages interpolate in log age; dust dims by 10^(-0.4 E(B-V) k)."""
    w, f0 = hl.rest_flam(2, 1e9, 0.0, 0, lines=False)
    _, _, flam, _ = hl.load_template(2)
    assert np.allclose(f0, flam[2] * hl._FLUX10)
    _, fmid = hl.rest_flam(2, 10**8.5, 0.0, 0, lines=False)
    assert np.allclose(fmid, 0.5 * (flam[1] + flam[2]) * hl._FLUX10)
    _, fd = hl.rest_flam(2, 1e9, 0.3, 1, lines=False)
    k = np.interp(w, *hl.dust_curve(1), left=0.0, right=0.0)
    assert np.allclose(fd, f0 * 10 ** (-0.4 * 0.3 * k))


def test_emission_lines(fake_lephare):
    """Blue galaxies get lines with LePhare's ratios (H-alpha/H-beta = 2.85); red ones none."""
    w, cont = hl.rest_flam(1, 1e8, 0.0, 0, lines=False)
    _, full = hl.rest_flam(1, 1e8, 0.0, 0, lines=True)
    extra = full - cont
    i_ha, i_hb = np.argmin(np.abs(w - 6562.8)), np.argmin(np.abs(w - 4861.4))
    width = np.gradient(w)
    assert extra[i_ha] * width[i_ha] / (extra[i_hb] * width[i_hb]) == pytest.approx(2.85, rel=1e-6)
    _, red_c = hl.rest_flam(2, 1e10, 0.0, 0, lines=False)
    _, red = hl.rest_flam(2, 1e10, 0.0, 0, lines=True)
    assert np.allclose(red, red_c)


def test_host_sed_observed_frame(fake_lephare):
    p = {"model": 2, "age": 1e9, "ebv": 0.1, "law": 0, "scale": 3.0}
    wave = np.geomspace(4000.0, 20000.0, 50)
    tw, fnu = hl.rest_fnu(2, 1e9, 0.1, 0)
    got = hl.host_sed(p, 0.5, wave)
    assert np.allclose(got, 3.0 * np.interp(wave / 1.5, tw, fnu))
    assert np.all(np.isnan(hl.host_sed({**p, "scale": -999.0}, 0.5, wave)))
    assert np.allclose(hl.host_sed(tuple(p.values()), 0.5, wave), got)


def test_object_columns_and_dispatch(fake_lephare):
    """Scales are moved to the object's redshift as the EAZY weights are; spectra use LePhare."""
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    fit = pd.DataFrame(
        {"id": [7, 8], "z": [0.3, 0.4], "model": [1, 2], "age": [1e8, 1e9], "ebv": [0.0, 0.2],
         "law": [0, 1], "scale": [2.0, np.nan]}
    ).set_index("id")  # fmt: skip
    head = pd.DataFrame({"SIM_REDSHIFT_CMB": [0.6, 0.5, 0.5]})
    cols = hl.object_columns(head, np.array([7, 8, -1]), cosmo, fit)
    move = (cosmo.luminosity_distance(0.3) / cosmo.luminosity_distance(0.6)).value ** 2 * 1.6 / 1.3
    assert cols["SIM_HOSTSED_LP_SCALE"].iloc[0] == pytest.approx(2.0 * move)
    assert cols["SIM_HOSTSED_LP_MODEL"].iloc[0] == 1
    assert (cols.iloc[1] == -999).all() and (cols.iloc[2] == -999).all()

    row = {**head.iloc[0].to_dict(), **cols.iloc[0].to_dict()}
    wave = np.geomspace(3000.0, 30000.0, 40)
    assert hl.has_params(row) and not hl.has_params({**row, "SIM_HOSTSED_LP_SCALE": -999})
    want = hl.host_sed(hl.row_params(row), 0.6, wave)
    assert np.allclose(hostsed.row_spectrum(row, wave), want)
    both = pd.concat([head, cols], axis=1)
    for c in hostsed.WEIGHT_COLUMNS:
        both[c] = -999.0
    both[hostsed.ZTEMPLATE_COLUMN] = -999.0
    spec = hostsed.object_spectra(both, wave)
    assert np.allclose(spec[0], want, rtol=1e-6)
    assert np.all(np.isnan(spec[1])) and np.all(np.isnan(spec[2]))
    assert hostsed.row_spectrum(both.iloc[1].to_dict(), wave) is None


def test_bad_model_name():
    with pytest.raises(ValueError, match="sed_model"):
        hostsed.object_columns(pd.DataFrame({"HOSTGAL_OBJID": [1]}), None, model="fsps")
