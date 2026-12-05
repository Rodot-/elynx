# cards

Survey cards: facts about each survey that a model can read. With these, a model can be tried on a survey it has
never seen, because it reads what the survey *is* (filter curves, depth, image sharpness) instead of a learned ID.

These cards were made by `elynx survey-cards`, from the surveys exactly as elynx simulates them. Remake them after
changing a survey, then commit them. A simulator test (`tests/test_cards.py`) fails when the ZTF card is out of date.

## Files

Each survey has two files, named by the survey label used in the datasets:

| File | Contents |
|---|---|
| `<LABEL>.yaml` | survey facts and per-band facts, with units and sources |
| `<LABEL>.curves.csv` | filter response curves: `band, wavelength_A, throughput` |

Surveys: DECAM, EUCLID, JWST, LSST, PS1, ROMAN, ZTF.

## What a card holds

Per survey:
- telescope name, ground or space, and telescope diameter (`aperture_m`), with a source
- detector read noise and dark current, where the simulation uses them
- cadence: how long the survey runs and how many visits it makes. Follow-up surveys (JWST) instead list the days after
  the trigger when they observe.
- sky area covered (lowest and highest declination)

Per band (most values give p10, p50 and p90 over all of the survey's visits in that band):
- `depth_5sigma_mag`: faintest point source seen at S/N 5 in one visit, in AB mag
- `psf_fwhm_arcsec`: how blurred stars look (full width at half maximum), in arcseconds
- `sky_noise_njy_per_arcsec`: sky noise in nJy, added up over 1 square arcsecond
- `zeropoint_mag_per_electron`: the AB mag that gives 1 electron in the exposure
- `exposure_s`: exposure time in seconds
- `saturation_mag`: point sources brighter than this saturate (`null` if not simulated)
- `pixel_scale_arcsec`: pixel size that the PHOT columns `PSF_SIG1` and `SKY_SIG` use

## Things to know

- **Throughputs are not all on the same footing.** The ZTF and DECam curves peak at 0.85-0.98, so they are probably the
  filter alone. LSST and Roman include the whole telescope and camera. The *shape* of each curve is fine to compare
  across surveys; the height is not.
- **Roman's curve file gives effective area (m²).** The card divides it by the area of the full 2.36 m mirror
  (4.37 m²) to get a 0-1 throughput. This is noted in `ROMAN.yaml`.
- **JWST's pixel scale is 0.031" for every band,** because the simulation uses that value for every band. The real
  long-wavelength camera has 0.063" pixels.
- **Euclid's pixel scale is per band:** 0.1" for VIS and 0.3" for NISP (Y, J, H).

## A card for a new survey

Copy one of these cards and change the values. Leave out what you do not know: missing values are allowed and are
masked. If a band's real curve is unknown, give an approximate one instead of rows in the CSV:

```yaml
bands:
  x:
    approx_curve: {shape: gaussian, center_A: 5000, width_A: 1000}   # or shape: tophat
```

Such bands are flagged as approximate. Check the card with `SurveyCard.load("my/CARD.yaml").validate()`, and use it in
an export with `Prepare(cards={"MYSURVEY": "my/CARD.yaml"})`.
