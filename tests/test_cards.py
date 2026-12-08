"""Survey cards (elynx.cards): measured the same way as the PHOT columns, and the shipped cards are
up to date."""

import numpy as np
import pytest
import yaml

from elynx import PROJECT_ROOT
from elynx.cards import _depth_5sigma, build_card, write_card

pytestmark = pytest.mark.slow  # needs the downloaded ZTF schedule

SHIPPED = PROJECT_ROOT / "packages" / "elynx_data" / "src" / "elynx_data" / "cards"


@pytest.fixture(scope="module")
def ztf():
    return build_card("ztf")


def test_depth_matches_the_schedule():
    """ZTF's schedule lists each visit's 5-sigma depth; the noise model must give S/N = 5 at that
    magnitude."""
    from elynx.surveys import build_survey

    s = build_survey("ztf")
    idx = np.sort(np.random.default_rng(0).choice(len(s.obstable), 500, replace=False))
    depth = 31.4 - 2.5 * np.log10(_depth_5sigma(s, idx))
    assert np.max(np.abs(depth - s.obstable["maglim"].to_numpy(float)[idx])) < 0.01


def test_shipped_ztf_card_is_up_to_date(ztf):
    """If this fails, the survey changed: run `elynx survey-cards` and commit the new cards."""
    card, curves = ztf
    shipped = yaml.safe_load((SHIPPED / "ZTF.yaml").read_text())
    for k in ("made", "made_by"):
        card.pop(k), shipped.pop(k)
    assert card == shipped


def test_card_files(ztf, tmp_path):
    card, curves = ztf
    files = write_card(card, curves, tmp_path)
    assert [f.name for f in files] == ["ZTF.yaml", "ZTF.curves.csv"]
    back = yaml.safe_load(files[0].read_text())
    assert set(back["bands"]) == {"g", "r", "i"} and back["site"] == "ground"
    g = back["bands"]["g"]
    assert g["pixel_scale_arcsec"] == 1.01 and g["exposure_s"]["p50"] == 30.0
    assert 19.5 < g["depth_5sigma_mag"]["p50"] < 21.5 and 1.5 < g["psf_fwhm_arcsec"]["p50"] < 3.0
    lines = files[1].read_text().splitlines()
    assert lines[0] == "band,wavelength_A,throughput" and len(lines) == 1 + sum(
        len(c) for c in curves.values()
    )
