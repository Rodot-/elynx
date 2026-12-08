# Plan: JWST data like `lightcurvelynx_jwst` (issue #13)

Status: PLAN ONLY (draft PR). Nothing below is built. Decisions for the user are at the end.

Source read: https://github.com/cndecoursey/lightcurvelynx_jwst at `7a924b9` (2026-12-04): `jwst_survey.py`
(1,562 lines), `utils.py`, `config/nircam.yaml`, `config/nircam_psf_nea.yaml`, tests, scripts, `TODO.md`.

## 1. What `lightcurvelynx_jwst` does

It builds LightCurveLynx observation tables for **JWST/NIRCam imaging programs**. It was written for JETS, the JADES
Extended Transient Survey (program 8060). A program is a fixed deep field visited again and again.

1. **Exposure tables**, one row per detector exposure, from three sources:
   - **planned programs:** an APT file (`.aptx`), with the detector positions on the sky from `pysiaf`;
   - **executed programs:** MAST keywords (nothing downloaded);
   - **executed programs:** the headers of stage-2 `*_cal.fits` files, plus the sky level measured in the image.

   Each row has the time, the pointing and roll, the detector, the filter, the readout pattern (`NGROUPS`,
   `NFRAMES`, `NINTS`, `TGROUP`), the calibration (`PHOTMJSR`, `PIXAR_SR`) and the sky level (MJy/sr). Plans get
   realistic timing (overheads per dither, per filter and per observation, measured in JETS).
2. **A NIRCam noise model built from the detector**, not from a depth table:
   - exposure time = NINTS × (NGROUPS − 1) × TGROUP;
   - read noise of a fitted ramp (Rauscher et al. 2007, Eq. 1, as used by the JWST ETC), from the CDS read noise;
   - zero point from PHOTMJSR, PIXAR_SR and the gain;
   - sky electrons from the sky in MJy/sr; dark current;
   - the PSF's noise-equivalent area from STPSF (a table per filter), or a Gaussian estimate as a fallback;
   - `err_scale` per channel, to match measured depths.
3. **Two surveys per program**, the short-wave (SW) and long-wave (LW) channels. Each has its own single-detector
   footprint, so an object is only observed when it falls on a detector.
4. **Calibration of plans from executed data:** a lookup by (filter, detector) of PHOTMJSR, sky and pixel area.
5. **Checks:** the 5σ depth per epoch and filter that the noise model implies, and a comparison of a plan with
   what was actually observed.
6. **Combining dithers:** an inverse-variance mean of an object's exposures in each (epoch, filter), as a stand-in
   for photometry on the stacked image.

Its `TODO.md` lists known gaps: subarrays, primary dithers and mosaics, and NIRCam taken in parallel are not handled
yet; `NIRCamObsTable` is made inside a function, so it can't be pickled. That last point matters for us, because
`elynx generate --jobs` uses several processes.

## 2. What elynx does now

- **JWST is follow-up**, triggered by LSST: 5 epochs (7, 21, 45, 90 and 180 days after the trigger, each plus up to
  3 days), 6 filters, 1 ks per filter, one pointing (`configs/surveys/jwst.yaml`, `src/elynx/surveys/jwst.py`).
- **Noise comes from a depth table**: the NIRCam sensitivity table scaled to 1 ks (`MaglimObsTable`). The sky is
  chosen so that a source at the depth has S/N = 5. The PSF area is Gaussian, and the read noise and dark current
  are single numbers.
- **No detector layout:** JWST is "location free" (no positions, no chip gaps).
- `jwst_truth` / `miri_truth` add noiseless fluxes only.

## 3. Feasibility

**Yes, with our API, in about 6–8 working days.** Nothing needs a new package, unless we read APT files ourselves
(see decision 2). The parts:

| What | Fits our API? | Work |
|---|---|---|
| Detector-based NIRCam noise | yes: a new `ObsTable` subclass next to `MaglimObsTable`, defined at module level so it can be pickled | 1 day |
| Survey from an exposure table (a file) | yes: a new survey builder; LightCurveLynx already searches footprints with a roll per row | 1.5 days |
| Objects placed inside a small field | new: today positions are drawn over the whole sky and then filtered, which can't find a 10 arcmin² field | 1 day |
| A program written in YAML (no APT needed) | yes: like the `custom` builder of the made-up surveys | 1 day |
| Triggering on the JWST program itself | already possible: `trigger: {surveys: [JWST_JETS]}` | config only |
| Combining dithers | new option in the output step | 0.5 day |
| Cards, docs, tests, checks | as for every survey | 1.5–2 days |

**What we would not copy:** `lightcurvelynx_jwst` has **no license**, so its code can't be reused. The plan uses
only the published formulas and NIRCam constants that it cites (Rauscher et al. 2007; JDox tables) and reads files
it writes (exposure tables, the STPSF area table). This is enough for the same results.

**Known hard parts:**
- **High redshift.** JETS finds supernovae out to z ≈ 5. Many of our templates don't reach far enough into the
  rest-frame UV: at z = 4, F090W samples 1,800 Å in the rest frame. Our band check already drops such bands, but the
  classes' redshift limits (`zmax`) would need to go higher for this mode, and some classes would have only a few
  usable bands.
- **Rates in a tiny field.** About 10 arcmin² per epoch gives few real events. For training sets we would draw the
  class sizes as now, and only use rates for an optional "expected counts" check.
- **Not detected by LSST.** Most JETS objects are far too faint for LSST, so this mode can't use the rule that
  objects must be detected by LSST (decision 1).

## 4. Proposed features (all optional; the current follow-up mode stays the default)

### 4.1 `noise: detector` for NIRCam (also for the follow-up mode)
- In `configs/surveys/jwst.yaml`: `noise: sensitivity_table` (today, default) or `noise: detector`.
- With `detector`, per filter: readout pattern (`readpatt`, `ngroups`, `nints`), sky in MJy/sr, PHOTMJSR and pixel
  area. Defaults come from public JDox and CRDS values, can be overridden per filter, or come from a lookup CSV in the
  format `lightcurvelynx_jwst` writes.
- PSF area: from a table in the format of `config/nircam_psf_nea.yaml` when one is given, otherwise Gaussian (with
  the same warning that this underestimates the noise).
- `err_scale` per channel.
- This also makes the follow-up depths physical. The 1 ks depth table becomes a check instead of an input.

### 4.2 New survey builder `jwst_program`, from an exposure table
- `exposures: path/to/table.parquet`, with the column names `lightcurvelynx_jwst` uses (`time`, `ra`, `dec`,
  `rotation`, `filter`, `detector`, `channel`, `ngroups`, `nframes`, `nints`, `tgroup`, `photmjsr`, `pixar_sr`,
  `sky_mjysr`, `epoch`, ...). So a table made from APT, MAST or cal files with their tool can be used as it is.
- The detector footprints and rolls are used, so chip gaps and dithers act as they really did.
- SW and LW: one survey with a per-channel footprint if LightCurveLynx allows it, otherwise two surveys
  (`JWST_SW`, `JWST_LW`); to be checked first.
- `epoch` is kept in PHOT, so `elynx_data` can group by epoch.

### 4.3 A program written in YAML (no APT, no `pysiaf`)
- Field centre, roll, epochs (a list of dates, or a cadence and a count), filters with their readout patterns,
  dithers, and overheads.
- The detectors are laid out from a fixed NIRCam layout in the file (two modules of 2×2 SW detectors and one LW
  detector each, with their gaps). This is approximate (about 1″) but good enough for which objects land on a
  detector.
- Lets users make JETS-like surveys, or invent new JWST programs, the way made-up surveys work.

### 4.4 Objects placed in the field
- A new sky option `sky: {field: from_survey}`: positions drawn uniformly inside the union of the program's
  footprints (with a margin), so every object is at least near the field. Where it falls on the detectors is then
  decided by the footprints, as for real.
- Counts per class stay as configured. An optional check prints how many objects the rates would predict for the
  field's area and time.

### 4.5 Trigger and redshift for this mode
- `trigger: {surveys: [JWST_JETS], min_detections: 2}` (already supported).
- Per-run redshift ranges that can go above today's class limits, still limited by each template's wavelength
  coverage (the band check stays).

### 4.6 Combining dithers
- Survey option `combine: per_epoch_filter`: after the noise is added, the exposures of one object in each
  (epoch, filter) are combined (inverse-variance weighted flux, error and time). `NEXP` records how many were
  combined. Same idea as their `stack_epochs`; both raw and combined can be kept.

### 4.7 Cards and checks
- The survey card for a program: depth per filter from the noise model, PSF, pixel size and exposure times.
- `elynx survey-cards` prints the 5σ depth per epoch and filter.

## 5. Checks before merging

1. **Same noise as `lightcurvelynx_jwst`:** run their `build_nircam_surveys` and our `noise: detector` on the same
   exposure table (their `tests/data/jw080600_epoch1_cal_header_summary.csv`). The flux errors must agree to 0.1%.
   Their code only needs LightCurveLynx for this, not `pysiaf`. It is used only as a reference in the scratchpad,
   never copied.
2. **Depths:** the 5σ depths for JETS epoch 1 against published JADES/JETS depths, with differences explained.
3. **Footprints:** objects at the detector centres are observed, objects in the gaps are not, and turning the roll
   moves them as expected (the check their `TODO.md` asks for).
4. **Nothing else changes:** the default JWST follow-up gives the same values as now (seeded run), and TRAIN_01–03
   rebuild exactly.
5. **Pickling:** a 2-class run with `--jobs 4` that includes the program survey.

## 6. Order

1. 4.1 detector noise (useful on its own, for the follow-up too), with check 5.1.
2. 4.2 exposure-table builder + 4.4 field placement + 4.5 trigger, with checks 5.3 and 5.5.
3. 4.6 combining dithers.
4. 4.3 YAML programs.
5. 4.7 cards, docs, and a small JETS-like example dataset (about 2 classes, under 1 GB).

## 7. Decisions for the user

1. **Trigger:** may a JWST-program dataset be triggered by the JWST program itself? The standing rule is that objects
   must be detected by LSST. This would be a separate dataset, and the rule would stay for the others.
2. **APT files:** reading APT files ourselves needs `pysiaf`, which is not on conda-forge (pip only). Proposed: don't
   read APT files; use exposure tables made with `lightcurvelynx_jwst`, or the YAML programs of 4.3.
3. **License:** `lightcurvelynx_jwst` has no license. The plan doesn't copy code. If you know the author, a license
   would allow closer reuse (for example the APT reader).
4. **Start with 4.1 alone** (smaller, also improves the current JWST follow-up), or build the whole program mode
   in one go?
5. **Should `noise: detector` become the default** for JWST follow-up in new datasets? It would change JWST errors
   in new datasets, not in TRAIN_01–03.
