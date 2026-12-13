# Plan: more real surveys (issue #36)

Status: user decisions 2026-12-12 (PR #71): order as proposed, one PR per step, parallel OK; made-up schedules
from published cadence/depth OK; NO approximate filter curves (leave a survey out until measured curves are found);
add new surveys to the TRAIN_04 run file and to TRAIN_03_dev with add-survey (TRAIN_03 is legacy, unchanged);
ULTRASAT/UVEX as follow-up by default with an option to run them independently. PR #71 = step 1 (ATLAS, SkyMapper).

## What exists
- Built-in surveys: LSST (trigger), ZTF, PS1, DECam, Roman, Euclid, JWST (follow-up), Swift (follow-up), each a
  builder in `src/elynx/surveys/` plus `configs/surveys/<name>.yaml` and a survey card
  (`packages/elynx_data/src/elynx_data/cards/`). Non-trigger surveys never decide which objects are kept, so any of
  them can be added to an existing dataset with `elynx add-survey` (exact noiseless fluxes from the stored settings).
- LightCurveLynx 0.8.3 already has `SkyMapperObsTable` (visit table, SVO filters `SkyMapper/SkyMapper.{u,v,g,r,i,z}`)
  and `ArgusHealpixObsTable` (Argus's own simulated schedule, in HEALPix pixels).
- SVO filter service (checked 2026-12-12): has ATLAS (`Misc/Atlas.cyan`, `Misc/Atlas.orange`) and SkyMapper; has
  nothing for BlackGEM, LS4, Argus, ULTRASAT or UVEX.

## Per survey: filters and schedule

| Survey | Filters | Schedule | Data to download |
|---|---|---|---|
| SkyMapper (2014-2021, south) | SVO uvgriz | **real visits**: the public DR4 image table (TAP, one query per sky stripe, cached) | ~0.5 GB? (DR4 images table) |
| ATLAS (2015-, 4 units, both hemispheres) | SVO cyan, orange | no public visit log: a made-up schedule from published numbers (Tonry+2018, Smith+2020): whole visible sky every ~2 nights (later ~1 night with 4 units), 4 x 30 s per night in one filter (orange most of the year, cyan near new moon), depth ~19.5-19.7 | SVO curves (kB) |
| BlackGEM (2023-, La Silla) | u, g, q, r, i, z (Groot+2024); curves from the paper/consortium if public, else approximate shapes marked `approx_curve` on the card | made-up from the published survey modes (Local Transient Survey: ~3 visits/night, q band, depth ~21-22) | small |
| LS4 (2025-, La Silla Schmidt) | g, r, i, z (ESO Schmidt + LSST-like filters?) — curves if published, else approximate | made-up from the survey paper (wide-fast public survey, ~2-day cadence, depth ~20.5-21) | small |
| Argus (planned) | g, r (Sloan-like); approximate | LightCurveLynx's Argus reader if Argus's simulated schedule is public; otherwise made-up (whole northern sky every night, 1-s/30-s/... co-adds, depth ~16-19.6 per stack) | Argus simulation file, if public |
| ULTRASAT (launch ~2027) | NUV 230-290 nm (Shvartzvald+2024); curve from the paper's data if public, else approximate | made-up: high-cadence fields (200 deg2, 300-s exposures, depth ~22.5 in 900 s) and an all-sky survey | small |
| UVEX (launch ~2030) | FUV, NUV (Kulkarni+2021); approximate | made-up: survey depth/cadence from the mission paper; follow-up mode like Swift | small |
| Roman HLTDS APT | already built | waits until the real APT file is published | — |

Made-up schedules reuse the code from the made-up surveys (`src/elynx/madeup.py`, `src/elynx/surveys/custom.py`):
cadence, seasons, weather losses, depth from telescope properties. They are labelled as made-up schedules on the
survey cards (filters are real where we have them).

## Wiring
- Each survey: a builder (`src/elynx/surveys/<name>.py`) or a survey file for the `custom` builder, a config file,
  a survey card, tests (depth matches what was asked; card valid; a seeded run unchanged for old surveys), docs.
- None of them is a trigger. Added to the TRAIN_04 run file (#28) only if you say so; TRAIN_01-03 unchanged
  (they can get them later with `elynx add-survey`).
- Downloads: to `$ELYNX_DATA_DIR` (now on the NVMe drive), one request at a time with pauses, cached, with a
  `scripts/fetch_*.py` for each that can be re-run; licences checked (SkyMapper DR4 and SVO are public).

## Order (proposal)
1. ATLAS and SkyMapper (real filters; SkyMapper with real visits).
2. BlackGEM and LS4 (ground, made-up schedules).
3. ULTRASAT and UVEX (ultraviolet, for shock cooling).
4. Argus (depends on whether its simulated schedule is public).
One PR per step, so each can be reviewed on its own.

## Step 2 (2026-12-13, branch blackgem)
- BlackGEM: measured whole-system curves found (Groot et al. 2024, Table 5, 5 nm bins; Table 4 = filter alone),
  parsed straight from the arXiv HTML by `scripts/fetch_blackgem_filters.py` (checks: 147 rows each, system <= filter).
  Builder `src/elynx/surveys/blackgem.py`: 3 telescopes, 2023-04-01 + 5 yr, dec < +30, 1.64 deg fields (11,503),
  oldest-visible-first, q + (u|i) per visit, about 200 visits per telescope per 9 h night, weather 0.2 -> q every
  ~8 nights. Depth medians q 21.3 / i 20.1 / u 19.3 (paper: q > 21, q-i 1.2, q-u ~2), capped at the dark-sky
  limits computed from the curves (0.60 m clear aperture, La Silla sky, 1.65" seeing, 7.5 e-): q 22.2 i 21.1 u 20.7.
  ZP/s u 22.10 g 23.54 q 24.25 r 23.37 i 23.22 z 22.33. Trial (100 SNIa-SALT3 + 100 SNII-Templates, rubin+atlas+
  blackgem): 98/100 observed, ~48 points per object, S/N>5 in 9% (Ia) and 1% (II).
- LS4: NO published curves (Miller et al. 2025 defers them to Lin et al. in prep) -> left out until published.
- Added to the TRAIN_04 run file.
- User's answers (PR #93, 2026-12-13): 1. keep the default schedule, other modes as options (q only via
  `second_bands: []`; new `fast_area` box option); 2. q median 21.3 for now, configurable (`depth`); no better
  published median found (TNS AstroNote 2024-75: 21 in grey sky; Figure 15 of the paper is a plot only);
  3. add BlackGEM to TRAIN_03_dev (main machine, unit elynx-night-dev-bg).
- Done 2026-12-13: add-survey blackgem on TRAIN_03_dev, run 5, 3 jobs, 11.4 min, peak RSS 8.4 GB; 25,908 objects
  with data, 1,146,527 rows; verify max rel. error 0 in all 40 classes; 18 GB. Copied to babybunny with rsync -c.

## TRAIN_03_dev progress (2026-12-12)
- babybunny: add-survey atlas + skymapper done for the 8 classes with 100 objects (CART ... PISN), all exact on
  rebuild. Every 1000-object class is OOM-killed at 7 GB (also with 1 job).
- Measured on one 1000-object SNII+HostXT_V19 chunk (jobs 1, verify 0): peak 5.5 GB = old surveys 1.6 GB + model
  0.4 + read 4.4 M-row PHOT chunk (sets A+B) +1.4 + merge/sort +0.8 + write +1.2. ATLAS alone 5.5 GB, SkyMapper
  alone 4.9 GB, so it is the chunk size, not ATLAS. Possible saving later: build only the old surveys add-survey
  needs (reference time axis, follow-up triggers), about 1 GB.
- Done 2026-12-12 (main machine, early start granted 21:10): copied TRAIN_03_dev to the NVMe drive, resumed
  add-survey run 4 with 3 jobs in a 30 GB scope: 21 min, peak RSS 9.4 GB (one process). 32 classes updated,
  the 8 from babybunny kept; 28,336/28,554 objects with data, 17,789,888 rows; verify max rel. error 0 in all
  40 classes. 17 -> 18 GB. Copied back to babybunny with rsync -c.
