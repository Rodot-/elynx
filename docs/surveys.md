# Surveys

Each survey is a {class}`elynx.surveys.base.SurveySetup`: a LightCurveLynx `ObsTable`
(pointings and per-visit noise columns), a `PassbandGroup` and a noise model.  The first survey
in the `surveys` list is the *reference survey* whose MJDs define the common time axis.

## Time shifting

Rubin, ZTF, PS1, Roman, Euclid and DECam observe(d) in different years.  For every object, the peak/reference
time `t0` is drawn uniformly inside the reference survey's time range.  For every other survey
an independent native time `t0_s` is drawn uniformly within that survey's own time range and the
object is observed with that survey's real (or synthetic) pointings around `t0_s`.  The shift
`SIM_TSHIFT_<S> = t0_s - t0` is stored in the HEAD table, and every PHOT row stores both the
common `MJD` and the survey's native `MJD_NATIVE`.  With `time_shift: fixed` a single offset per
survey is used instead.

## Sky positions

Positions are drawn uniformly on the sphere within `sky.dec_min < dec < sky.dec_max`
(default -32 to +15 deg, the joint Rubin/ZTF/PS1 footprint) and are kept only if every
*spatial* survey covers them with at least `min_visits` pointings over its lifetime.
*Location-free* surveys (Roman HLTDS, Euclid, DECam, PS1-MDS) ignore position: their small fields are
re-centred on each object.

## Rubin (LSST)

* OpSim `baseline_v5.3.7_10yrs` (1.81 million visits, 2026-2036), LightCurveLynx `OpSim`.
* Noise: LightCurveLynx Poisson model using OpSim seeing, sky brightness, airmass-dependent
  zero points and exposure times.
* Optional, off by default: `noise_model: uncle_val` (in `configs/surveys/rubin.yaml` or
  `survey_overrides`) uses LightCurveLynx's uncle-val model (LightCurveLynx 0.8.3 or later). It was
  trained on real Rubin Data Preview 2 measurements and scales each error to the scatter real Rubin
  data shows: about the same for faint sources, about 1.2 times larger at 3,000 nJy (22.2 mag),
  2.3 times at 30,000 nJy (19.7 mag) and 2.7 times at 300,000 nJy (17.2 mag) (medians over the
  schedule). The noise drawn matches the new errors.
  * The model file (about 1 MB) is downloaded once into `data/cache/lightcurvelynx`.
  * With `uncle_val: {store_uncorrected: true}`, the simple error is also written as
    `SIM_FLUXCALERR_UNCORR`.
  * Inputs that our schedule doesn't have use the model's defaults: a point source, at a typical
    detector position.
  * For another survey, give a model trained on its data with `uncle_val: {model_path: ...}`; the
    Rubin model is refused for other surveys.
  * Needs `onnxruntime`, which is in `environment.yml` (pip: `pip install onnxruntime`).
* Filters `u g r i z y` (LSST throughputs).

## ZTF

* Real public observation log from IRSA (`ztf_current_meta_sci`), aggregated to one row per
  exposure (field centre, filter, MJD, exposure time, mean 5-sigma limiting magnitude, seeing),
  2019-01-01 to 2022-01-01.  Field radius 3.87 deg.
* Noise: {class}`elynx.surveys.base.MaglimObsTable` derives sky background so that a point
  source at each exposure's limiting magnitude has S/N = 5 (Poisson model, gain-corrected
  instrumental zero points).
* Filters `g r i` (sncosmo `ztfg/r/i`).

## Pan-STARRS1 (synthetic)

Frame-level PS1 metadata is not public through the PS1 DR2 TAP service, so the cadence is
estimated from published survey statistics ([Chambers et al. 2016](#ref-chambers2016)):

* **3pi** (default): May 2010 - Mar 2014, dec > -30, quasi-uniform field grid (2.65 deg spacing,
  1.5 deg radius); fields observed within +-75 d of opposition; ~1.7 TTI pairs (2 exposures
  15 min apart) per filter per year; single-exposure depths g,r,i,z,y = 22.0, 21.8, 21.5, 20.9,
  19.7 (scatter 0.25 mag); exposure times 43/40/45/30/30 s.
* **mds** (`--ps1-mode mds`): location-free Medium Deep cadence, nightly g+r / i / z rotation with
  y near full moon, ~23.3 mag nightly depth, 180-day seasons.
* Filters `g r i z y` (sncosmo `ps1::*`).

## Roman (synthetic HLTDS)

* Reference High Latitude Time Domain Survey ([Rose et al. 2021](#ref-rose2021)): 2 years from 2027-01-01, 5-day
  cadence, 5% missed visits.
* Wide tier (19 deg^2): F062 (160 s), F087, F106, F129 (100 s); deep tier (4.2 deg^2): F106,
  F129, F158 (300 s), F184 (900 s).  Each object is assigned a tier with probability proportional
  to area.
* Noise: LightCurveLynx Roman model (zodiacal + thermal background, zero points and PSF areas
  from the public Roman technical information, MultiAccum read noise of [Rose et al. 2025](#ref-rose2025)).

## Euclid (synthetic)

* Location free with three tiers chosen per object: **wide** (one visit at a random epoch of the
  6-year Wide survey from 2024-02-14; 2,000 sub-fields with one visit each), **deep** (Euclid Deep
  Fields, a visit every ~55 days) and **none** (outside the Euclid footprint).  Default weights:
  wide 0.45 (fraction of the simulated sky band in the Wide footprint), deep 53 deg^2 / sky-band
  area, rest none (`tier_weights` overrides).
* Each visit: VIS and NISP Y, J, H within ~1.2 h; per-visit 5-sigma point-source depths
  25.9 / 24.3 / 24.5 / 24.4 (scatter 0.15), exposure 2264 s (VIS) and 349 s (NISP).  Noise via
  `MaglimObsTable` (approximate published depths and zero points; configurable).
* Filters from the SVO Filter Profile Service (`Euclid/VIS.vis`, `Euclid/NISP.Y/J/H`), cached in
  `data/passbands/svo`.

## DECam / Dark Energy Survey (synthetic)

* Location free with tiers chosen per object (`configs/surveys/decam.yaml`):
  * **`sn_<field>`**: the 10 DES supernova fields (8 shallow: C1, C2, E1, E2, S1, S2, X1, X2;
    2 deep: C3, X3; ~2.7 deg^2 each), griz every ~7 days (x U(0.7, 1.3), 15% of visits lost to
    weather) during five August-February seasons from 2013-08-31.  Per-visit 5-sigma depths:
    shallow 23.7 / 23.6 / 23.5 / 23.3, deep 24.6 / 24.6 / 24.5 / 24.3 ([Kessler et al. 2015](#ref-kessler2015);
    [Smith et al. 2020](#ref-smith2020)).
  * **`wide_<k>`**: the DES Wide survey (~5000 deg^2), ~10 random 90-s epochs per band in grizY
    over six seasons; 5-sigma depths 24.3 / 24.1 / 23.5 / 22.9 / 21.4 (from the DES DR1 10-sigma
    single-epoch depths).  1,000 sub-fields with independent epochs.
  * **`none`**: outside the DES footprint.
* Default weights by area: SN fields 27 deg^2 / sky-band area (~0.17%), Wide
  `wide_coverage_fraction` = 0.12 of the sky band; `tier_weights` overrides (e.g. to get more DECam
  light curves than the real footprint gives).  `SIM_FIELDGROUP_DECAM` records the tier.
* Depth scatter 0.25 mag, PSF FWHM 0.9-1.2" (log-normal scatter 0.15), 0.263"/pix, read noise 7 e-.
  Filters: SVO `CTIO/DECam.{g,r,i,z,Y}`.  All values approximate and configurable.
* DECam is not in TRAIN_02's original survey list: it was added afterwards with
  `elynx add-survey` (see {doc}`datasets`); TRAIN_03 has it from the start.  It never takes part in the trigger.

## JWST (follow-up)

* JWST has no transient survey, so it is simulated as **follow-up triggered by LSST**: for a
  fraction `fraction` (default 1) of the objects that pass the LSST trigger, NIRCam imaging is
  taken `delays_days` = 7, 21, 45, 90, 180 days (+ U(0, 3) d) after `MJD_TRIGGER` in F115W, F150W,
  F200W, F277W, F356W, F444W.  `FOLLOWUP_JWST` in HEAD flags these objects.
* 1 ks per filter and epoch; 5-sigma depths from the NIRCam sensitivity table (10 sigma in
  10 ks) scaled to 1 ks: 27.5-28.5 mag.  All eight wide filters (F070W-F444W) are on the TRUEGRID.
* Follow-up observations never affect the trigger; they count for `MJD_DETECT_LAST`.

## Rubin target of opportunity (follow-up of GW alerts)

* `rubin_too` (label `LSST_TOO`) observes objects of GW-found classes (KN-GW) after the alert, with the "gold"
  sequence of the Rubin ToO plan ({ref}`Andreoni et al. 2024 <ref-andreoni2024>`): on night 0 three scans in g, r
  and i at 120 s, then r and i at 180 s on nights 1, 2 and 3. Night 0 starts U(0, 1) days after the merger (our
  choice); the scans are 0.1 days apart.
* `fraction: 0.33`: about a third of GW events are in Rubin's night sky with templates (Andreoni et al. 2024).
  Not in TRAIN_01-03; in the ELYNX_FULL_01 run file (`configs/runs/training.yaml`).
* Depths: the median 30-second OpSim depth per band plus 1.25 log10(t / 30 s); seeing, sky and airmass are the
  OpSim medians. Other classes are never followed up (they have no GW alert). `FOLLOWUP_LSST_TOO` in HEAD.
* Survey files can give each follow-up epoch its own filters and exposure time (`epochs:` with `delay_days`,
  `filters`, `exptime`, and `start_days` for the wait before the first one).

## Swift UVOT (follow-up)

Swift's UV/optical telescope adds the **ultraviolet** (about 160-610 nm), which no other survey here covers. Swift
doesn't run a survey: it observes targets someone asks for. So, like JWST, it is simulated as **follow-up of objects
that pass the LSST trigger** (`configs/surveys/swift.yaml`; not in TRAIN_01-03; in the ELYNX_FULL_01 run file
`configs/runs/training.yaml`). `FOLLOWUP_SWIFT` in HEAD flags the objects it observed.

* **Filters:** UVW2, UVM2, UVW1, U, B and V, all six in every visit. Curves from the SVO filter service (the
  {ref}`Breeveld et al. 2011 <ref-breeveld2011>` effective areas, which include the UVW2 and UVW1 red leaks).
* **Which objects** (`select.mode`):
  * `brightness` (default): the noiseless LSST *g* or *r* light curve gets brighter than `peak_mag` = 18.5 (AB),
    as for objects bright enough for real Swift requests;
  * `redshift`: redshift below `zmax` (default 0.05; most Swift supernovae are within z = 0.02,
    {ref}`Brown et al. 2014 <ref-brown2014>`);
  * `fraction`: a random share `fraction` of the triggered objects;
  * `all`: no selection: every object gets Swift data (for example with `schedule: full`, to train on full
    Swift light curves of every class).
* **When** (`schedule`):
  * `trigger` (default), like the Swift supernova programmes ({ref}`Brown et al. 2014 <ref-brown2014>`): a first
    visit 1-3 days after `MJD_TRIGGER`, then every 2 days until day 30, then every 5 days until day 60, each visit
    moved by up to 0.3 days;
  * `full`: a visit every 2 days across the object's whole time window, from before the explosion to the end, with
    a random start. It doesn't depend on when any survey detected the object, so a model can learn full Swift light
    curves without learning when each survey first saw the object.
* **Exposure:** `visit_exptime` = 2000 s per visit, split as UVOT's supernova mode 0x223f does
  (`exposure_split: mode`: UVM2 33%, UVW2 25%, UVW1 17%, U, B and V 8% each), or `equal` time per filter.
* **Depth and noise:** each filter's 5-sigma depth follows from its AB zero point in a 5" aperture
  ({ref}`Breeveld et al. 2011 <ref-breeveld2011>`), its median sky background in that aperture
  ({ref}`Breeveld et al. 2010 <ref-breeveld2010>`, Table 4) and its exposure, with Poisson noise only (UVOT counts
  photons; no read noise). With the default split: UVW2 21.6, UVM2 21.4, UVW1 20.9, U 19.9, B 19.2, V 18.3 (AB).
  PSF widths are from Breeveld et al. 2010 (Table 1); pixels are 0.502". Sources brighter than about 13 mag are
  flagged as saturated (coincidence loss).
* **Models without UV light:** a band is left out for an object when the model covers less than 95% of the filter
  in the object's rest frame, as for every survey. Models that stop at 200-300 nm get U, B and V points but no UV
  points. At z = 0.02 that is (checked with each model's first template): **SNIa-SALT2, SNIa-SALT3, SNIa-Lensed**
  (SALT, from 200 nm), **SNIa-BayeSN** (from 300 nm), **SNIb-Templates, SNIc-Templates** and **SNII-Templates**
  (from 240-280 nm). All other classes cover UVW2, UVM2 and UVW1 (KN_K17 not checked). For Type Ia supernovae with
  UV points, use SNIa-Hsiao or the Nugent templates.

## ATLAS (made-up schedule)

ATLAS ([Tonry et al. 2018](#ref-tonry2018)) watches the whole night sky with small (0.5 m) wide-field telescopes, about 19.5 mag deep.
It publishes no list of its exposures, so, as for Pan-STARRS1, the **schedule is made up from published numbers**
(`src/elynx/surveys/atlas.py`, `configs/surveys/atlas.yaml`); the **filter curves are real** (SVO `Misc/Atlas.cyan`
and `Misc/Atlas.orange`, total throughput including the atmosphere).

- **Units:** the two Hawaii telescopes, Haleakala (from June 2015) and Mauna Loa (from February 2017), to the end of
  2021. The southern units (Chile, South Africa) are left out: their start dates and numbers were not in the papers.
- **Schedule:** together they cover the sky north of dec -50 every 2 nights; each field gets four 30 s exposures about
  15 minutes apart. About 750 exposures per telescope per night (published: about 900); 30% of nights lost to weather.
- **Filters:** Haleakala uses cyan (c, 420-650 nm) within 7 days of new moon and orange (o, 560-820 nm) otherwise;
  Mauna Loa stays in o.
- **Depth:** median 5-sigma 19.5 in c and 19.0 in o per exposure ([Smith et al. 2020](#ref-smith2020atlas)), spread 0.35 mag, at most 19.8.
- **Camera:** 1.86 arcsec pixels, read noise 11 e-, seeing about 3.7-5 arcsec.
- **Every exposure is kept** by default (about 600 points per object over a 2-year window), as ATLAS's own forced
  photometry reports them. `nightly_stack: true` combines each night's 4 exposures of a field into one point: a
  quarter of the rows (about 40 GB less per million objects) and 0.75 mag deeper.

It never decides which objects are kept (not a trigger). The schedule is cached in `$ELYNX_DATA_DIR/atlas`.

## SkyMapper (real exposures)

SkyMapper's Southern Survey ([Onken et al. 2024](#ref-onken2024)) imaged the southern sky in six filters (u, v, g, r, i, z) from 2014
to 2021 with a 1.35 m telescope. Its **real exposures** are used: the public DR4 image table, Main Survey (100 s) and
Shallow Survey (5-40 s) images, about 400,000 exposures (`src/elynx/surveys/skymapper.py`,
`configs/surveys/skymapper.yaml`).

- **Download once:** `python scripts/fetch_skymapper_visits.py` (about 30 small requests to the SkyMapper TAP
  service, 10 s apart; saved in `$ELYNX_DATA_DIR/skymapper`).
- **Depth of each exposure** comes from its measured zero point, sky level and seeing, with the DR4 camera gain
  (0.75 ADU per electron) and a read noise of 10 e-.
- **Filter curves:** SVO ([Bessell et al. 2011](#ref-bessell2011)), including the atmosphere. They are **normalized to a peak of 1**, so
  their heights are not real throughputs; the survey card says so.
- Few transients get many points: SkyMapper visited each field only a handful of times per filter over 7 years.

It never decides which objects are kept (not a trigger).

## BlackGEM (made-up schedule)

BlackGEM ([Groot et al. 2024](#ref-groot2024)) is three 0.65 m telescopes at La Silla, Chile, that have searched the
southern sky for transients since April 2023, about 21 mag deep in 60 s. It publishes no list of its exposures, so, as
for ATLAS, the **schedule is made up from published numbers** (`src/elynx/surveys/blackgem.py`,
`configs/surveys/blackgem.yaml`); the **filter curves are measured** (Table 5 of the paper: the whole system from the
top of the atmosphere, in 5 nm steps).

- **Download once:** `python scripts/fetch_blackgem_filters.py` (one request to the paper's arXiv page; saved in
  `$ELYNX_DATA_DIR/passbands/BlackGEM`).
- **Telescopes and sky:** three telescopes from 2023-04-01 for five years, fields of 2.7 deg² south of dec +30
  (about 11,500 fields), 20% of telescope-nights lost to weather.
- **Schedule (our choice):** how BlackGEM shares its time between its survey modes is not published. Each night,
  each telescope observes the visible fields that have waited longest: a 60 s exposure in q (the broad 440-720 nm
  band used to find transients), then one in u or i, taking turns. That gives a q point about every 8 nights per
  field. Two options:
  - `second_bands` changes the second band (`[]`: q only);
  - `fast_area: {ra: [lo, hi], dec: [lo, hi], share: f}` gives a share `f` of each night's visits to the fields in
    an RA/dec box (oldest first), so they are seen more often, as in BlackGEM's fast survey of selected fields.
    The RA range may wrap through 0 (for example `[330, 30]`).
- **Depth (median 5-sigma per 60 s):** q 21.3 ("deeper than 21" in the paper; a TNS AstroNote gives 21 in grey
  sky, so the median over dark and grey nights is a little deeper; set `depth` to change it), i 20.1 and u 19.3 (the paper's
  q-i and q-u differences, 1.2 and about 2 mag); spread 0.35 mag, never deeper than the dark-sky limit computed from
  the curves (q 22.2, i 21.1, u 20.7). g, r and z (not used by default) are set from the curves' differences to q.
- **Camera:** 0.564 arcsec pixels, read noise 7.5 e-, seeing 1.65 arcsec in q and i, 1.9 in u. The zero points
  come from the measured curves and a 0.60 m clear aperture.

It never decides which objects are kept (not a trigger). The schedule is cached in `$ELYNX_DATA_DIR/blackgem`.

**LS4** (La Silla Schmidt Southern Survey) is not added yet: its filter curves are not published (the survey paper,
Miller et al. 2025, refers to a paper in preparation), and elynx uses only measured curves.

## Detection efficiency

False (bogus) detections, an option off by default, are on the {doc}`simulation` page.

By default a point is a **detection** (PHOTFLAG 4096) when its S/N is at least `snr_detect` (5 for every
survey). Real pipelines are not that sharp: some points above S/N 5 are missed and a few fainter ones are
found. A survey's `detection` section replaces the hard cut with a **detection probability that depends on
S/N**, read from a measured curve in SNANA's format, as ELAsTiCC and PLAsTiCC did
([issue #38](https://github.com/Rodot-/elynx/issues/38)):

```yaml
survey_overrides:           # in a run file
  rubin:
    detection:
      efficiency: plasticc_searcheff/LSST_SEARCHEFF_PIPELINE.DAT.gz   # relative to the data folder
      band_map: {y: Y}      # elynx band -> band in the file
```

- Each point is detected with probability eff(band, S/N). Only **positive** S/N can be a detection
  (SNANA uses |S/N|, so it also counts strongly negative points; elynx does not).
- The probability is stored per point as `SIM_DETECT_PROB`, so users can redo the selection.
- The detection draws use their own random numbers (from the run seed, class, object and survey), and the
  noiseless fluxes don't change. The noisy fluxes of some objects do: objects in a batch share one random
  stream, and when a detection moves an object's trigger, the draws that follow it (follow-up visits, the
  spectroscopic redshift) change, and with them the noise of later objects in that batch. So a run with the
  option is a different random sample, not the same objects with new flags.
- Between tabulated S/N values the curve is interpolated; above the last value the last efficiency is
  kept (as SNANA does), and below the first it is 0.

The curves (downloaded with `scripts/fetch_plasticc_searcheff.py` and `scripts/fetch_sndata_root.py`):

| Survey | Curve | Source | At S/N 5 | Band map |
|---|---|---|---|---|
| LSST | `LSST_SEARCHEFF_PIPELINE` (PLAsTiCC, ELAsTiCC) | DES curve copied to LSST ({ref}`Kessler et al. 2019 <ref-kessler2019>`) | 33–47% by band | y → Y (Y = z in the file) |
| DECam | `SEARCHEFF_PIPELINE_DES` | fake supernovae recovered by DES's difference imaging ({ref}`Kessler et al. 2015 <ref-kessler2015>`) | 33–47% | Y → z |
| Pan-STARRS1 | `SEARCHEFF_PIPELINE_PS1_Pantheon` | Pantheon ({ref}`Jones et al. 2017 <ref-jones2017>`, {ref}`Scolnic et al. 2018 <ref-scolnic2018>`) | 43–54% | y → z |
| Roman | `SEARCHEFF_PIPELINE_ROMAN` | SNANA's rough step: 0 below S/N 4.5, 0.5 at 5, 1 above 5.5 | 50% | F062 → R, F087 → Z, F106 → Y, F129 → J, F158 → H, F184 → F |

The Pan-STARRS1 curve is measured and noisy at high S/N: its last z-band value is 0.83, so bright z-band
points are detected 83% of the time. Every other survey (ZTF, Euclid, ATLAS, SkyMapper, JWST, Swift, made-up
surveys) keeps the hard cut; no published curve was found for them. The training run file
(`configs/runs/training.yaml`, ELYNX_FULL_01) turns the four curves on; TRAIN_01–03 use the hard cut.

In a trial with the training settings (300 SNIa-SALT3 and 300 TDE, same seed): the share of points detected
at LSST S/N 3–5 / 5–7 / 7–10 / above 10 went from 0 / 100 / 100 / 100% to 18 / 63 / 92 / 99%, and from
0 / 100 / 100 / 100% to 21 / 59 / 74 / 90% for Pan-STARRS1. Detections per object fell slightly (LSST: 17.1 →
16.4), and the trigger efficiency hardly changed (SN Ia 23.1% both; TDE 16.2% → 16.7%, within the noise of 300
objects), because the trigger needs only 2 detections in LSST or ZTF.

## Survey cards

`elynx survey-cards` writes a *survey card* for each survey: facts that any real survey publishes, so a model can read
what a survey *is* instead of learning a survey ID. The cards are measured from the surveys exactly as they are
simulated, with the same formulas as the PHOT columns. They are stored in the `elynx_data` package
(`packages/elynx_data/src/elynx_data/cards/`). The README there explains each value.

| Survey | Bands | Typical depth (5σ, AB) | Typical PSF FWHM | Pixel |
|---|---|---|---|---|
| LSST | ugrizy | 22.2-24.7 | 1.0-1.2" | 0.2" |
| ZTF | gri | 20.1-20.4 | 1.8-2.2" | 1.01" |
| PS1 | grizy | 19.7-22.0 | 1.0-1.3" | 0.258" |
| DECam | grizY | 21.4-24.3 | 0.9-1.2" | 0.263" |
| Roman | F062-F184 | 26.3-27.1 | 0.14-0.29" | 0.11" |
| Euclid | VIS, Y, J, H | 24.3-25.9 | 0.17-0.49" | 0.1" / 0.3" |
| JWST | F115W-F444W | 27.5-28.5 | 0.05-0.14" | 0.031" |
| Swift | UVW2-V | 18.3-21.6 | 2.2-2.9" | 0.502" |

**Atmosphere in the curves:** the LSST, Pan-STARRS1 and DECam curves include the atmosphere (LSST and Pan-STARRS1 at
airmass 1.2; SVO doesn't give DECam's airmass), while the ZTF curves are the filter and camera only. Each card records this as `curves.includes_atmosphere`
(`null` for space surveys) and explains it in its `notes` section, so compare curve heights across ground surveys
with care.

### A different atmosphere for every visit (real ground surveys)

With `atmosphere_per_visit_real: true` in the run file ([issue #172](https://github.com/Rodot-/elynx/issues/172)),
LSST, ZTF, Pan-STARRS1, DECam, ATLAS, SkyMapper and BlackGEM get a different atmosphere for every visit. It is off by default and on in
the ELYNX_FULL_01 run file (`configs/runs/training.yaml`). This works like the per-visit atmosphere of made-up surveys
({doc}`madeup_surveys`), with two differences:

- **Where the airmass comes from:**
  - **LSST, ZTF and SkyMapper** use the airmass their schedules record (OpSim's `airmass` column, ZTF's observing
    log, SkyMapper's DR4 image table).
  - **ATLAS's and BlackGEM's** made-up schedules observe each field near its highest point from known sites (ATLAS's
    two Hawaii units; La Silla), so each exposure's airmass follows from the site, the time and the field (medians
    1.19 and 1.11).
  - **Pan-STARRS1 and DECam** have made-up schedules with no time of night, so their airmass is drawn as for made-up
    surveys: from the site's latitude (Haleakalā 20.71°, Cerro Tololo −30.17°), the object's declination and the
    hour angle, kept below airmass 2.

  Above 3.0 the airmass counts as 3.0; a few ZTF exposures go up to 5.7, and 1% of ATLAS's are above 3. The water
  vapour is drawn once per night, around `pwv_mm`.
- **The atmosphere already in the curves.** The LSST, Pan-STARRS1 and DECam curves include a standard atmosphere at
  airmass 1.2 (DECam's are the DES DR1 standard bandpasses), and BlackGEM's one at airmass 1.0 (from the top of the
  atmosphere at zenith). The ATLAS and SkyMapper curves include one at an airmass their sources don't give; elynx
  assumes 1.2. This atmosphere is divided out first, so a visit at the standard airmass changes nothing.
  ZTF's curves have no atmosphere, so every ZTF visit gets the whole atmosphere at its airmass.

As for made-up surveys, each visit is calibrated on a G-type star, and the survey's own curve stays the standard
(`SIM_FLUXCAL_TRUE`). What is left is the colour error, in `SIM_ATM_DMAG`, next to `SIM_AIRMASS` and `SIM_PWV_MM`.
At airmass 2.9, a 30,000 K object reads 28 mmag fainter and a 3,000 K one 107 mmag brighter in LSST's u band
(27 and 24 mmag in g, 5 and 8 in r, about 2 in i and z, 9 and 11 in y). The bluest band of the others at the same
airmass: Pan-STARRS1 g 21 and 20 mmag, DECam g 25 and 22, ATLAS c 23 and 23, SkyMapper u 48 and 44, BlackGEM u 31
and 22; ZTF's g band at airmass 2.8: 32 and 31.
Because ZTF's standard curve has no atmosphere, ZTF has a colour error even at airmass 1 (12 and 11 mmag in g).

The settings are in each survey's file, in a `visit_atmosphere` section: `airmass_column` (or `null` with a
`latitude` and an `airmass_limit` to draw it), `standard` (the atmosphere already in the curves, or `null`), `pwv_mm`,
`pwv_night_sigma`, `pwv_drift` and `trim_quantile`. Water vapour changes only bands past 950 nm (LSST's and
Pan-STARRS1's y, DECam's Y), because the optical part of the atmosphere model has a fixed amount of water. The space
surveys don't have the section.

The PHOT columns `PSF_SIG1` and `SKY_SIG` are per pixel, and pixel sizes differ between surveys. The cards give each
band's pixel size, so `elynx_data` can convert them to the same units for every survey: PSF width in arcseconds, and
sky noise in nJy in 1 square arcsecond.

## Made-up surveys

Surveys that don't exist, with your own filters, schedule and telescope (`builder: custom`), written by hand or drawn
at random with `elynx make-surveys`. They are location free, observe a share `coverage` of the objects, never trigger
unless asked, and write no TRUEGRID rows by default. See {doc}`madeup_surveys`.

## Truth-only bands

`euclid_truth`, `jwst_truth` and `miri_truth` add noiseless TRUEGRID fluxes in those filters
without simulated observations (use them *instead of* `euclid` / `jwst`).  Any SVO filters can be
added with a YAML file containing `builder: truth`, `label` and `svo: {band: SVO id}`.  Bands are
only filled where the model covers >= 95% of the band in the rest frame; most SED libraries end at
1-2.5 um, so MIRI is only filled at high redshift.
