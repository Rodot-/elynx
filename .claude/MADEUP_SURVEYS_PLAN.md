# Plan G: made-up surveys (written 2026-12-06)

Goal (FUTURE_FEATURES G): observe the simulated objects with invented surveys, so a model learns what a
survey *is* from its survey card, not from a survey name, and can be tested on surveys it never saw.

## Decisions (user, 2026-12-06)
- Which dataset gets the made-up surveys (TRAIN_03 or a new TRAIN_04): decide after the 2-class pilot,
  from its measured size and time.
- TRUEGRID for made-up bands: off by default (an option turns it on per survey).
- Keep the documentation up to date with every change, not only before pushing.

## Status
- 2026-12-06: PR A (G1-G3, simulator) built on branch `madeup-surveys`: tests pass (fast and slow), docs updated.
  Differences from the plan: table mode also accepts `field_group`; per-band `delta_wave`/`trim_quantile` (needed for
  an exact ZTF copy); seeing is drawn once per survey; the size estimate is rough (about 20-40% low on a test run).
- 2026-12-06: PR A merged (#6). Development moved to babybunny (see NOTES).
- 2026-12-06: PR B (G4, elynx_data) built on babybunny, branch `madeup-surveys-data`: Catalog.cards, cards
  copied into exports, survey_sets as a bool table, Balance(survey_groups), split_surveys, cross_survey,
  recipes.cross_survey; 9 new tests. Next: the first cross-survey score on a pilot, then the run (G5).

## What exists and how G fits

| Part | Today | G adds |
|---|---|---|
| Survey builders (`src/elynx/surveys`) | 7 hand-written builders; noise from `MaglimObsTable` (depth, PSF, exposure, zero point) | one `custom` builder, driven only by a YAML file |
| Location-free surveys (DECam, Euclid, Roman) | each object is put in one "field group" with a probability; `none` = not observed | made-up surveys use the same idea: `coverage` = chance an object is observed, many field groups = many independent schedules |
| `elynx add-survey` | adds a survey to an existing dataset, never triggers, old values unchanged | adds a whole pool of made-up surveys in one run |
| Survey cards (`elynx survey-cards`) | 7 cards inside `elynx_data` | a card for every made-up survey, `made_up: true`, stored with the dataset |
| `elynx_data` | card band features, `survey_split(where=...)`, keep/drop surveys, balance by survey set | finds dataset cards itself, splits surveys into train/val/test, handles many surveys |

The trigger is unchanged: objects must be detected by LSST (user decision). Made-up surveys never trigger in
existing datasets, and by default not in new ones either.

## G1. The `custom` survey builder (simulator)

One YAML file per survey (`builder: custom`). Every value has a default, so a file can be short.

1. **Filters** (`filters:` one entry per band):
   - shapes: `tophat`, `gaussian`, `smooth` (top-hat with soft edges), `file` (wavelength, throughput),
     or `real` (an existing band, e.g. `DECAM:r` or an SVO ID, optionally shifted and stretched);
   - `peak` throughput = the whole system (mirror, camera, detector, atmosphere), as for LSST and Roman;
   - bands outside a class model's wavelength range are skipped, as now.
2. **Schedule** (`schedule:`):
   - start, duration, seasons (length and gap), cadence and its scatter, filters per visit and their order,
     weather loss, nights per visit block;
   - tiers (e.g. `deep` and `wide`, each with its own cadence, depth and share of objects);
   - `n_groups` independent copies of each tier's schedule, so objects don't all share the same visit dates;
   - `coverage`: the share of objects the survey observes at all (the rest are `none`);
   - or `table:` a visit table (time, filter, and optionally depth, PSF, exposure, ra/dec for a real footprint).
3. **Properties** (per survey, per band where it makes sense): aperture, ground or space, pixel size,
   PSF width and its scatter, sky brightness [mag/arcsec²], read noise, dark current, exposure time,
   saturation, depth.
   - **Depth is given or computed, never both.** Computed: electrons from the aperture and the filter curve,
     sky from the sky brightness, then the depth where S/N = 5. Given: the existing `MaglimObsTable` path.
   - Default sky brightness: a dark ground sky or the zodiacal light for space, read off a small table by
     wavelength; it can be set per band.
   - A warning when both a depth and the properties that set it are given and they disagree by > 0.2 mag.
4. Output: a normal `SurveySetup`, so `generate`, `add-survey`, cards and noise all work unchanged.
   The existing per-band pixel-scale special case for Euclid becomes a general `meta["pixel_scale"]` per band.

## G2. Random surveys: `elynx make-surveys`

`elynx make-surveys --recipe configs/madeup/<recipe>.yaml --n 40 --seed 1 --out configs/surveys/madeup/<set>`

- A recipe gives ranges or choices for everything in G1 (number of bands, band centres and widths, shapes,
  aperture, site, cadence, seasons, depth or properties, coverage).
- Labels: `<prefix><k>`, e.g. `MU001` … `MU040` (prefix set in the recipe; the set name goes in each card).
- Impossible surveys are thrown out and redrawn, with the reason logged:
  - deeper than the aperture and exposure allow, even with no sky and no read noise;
  - a PSF sharper than the diffraction limit (about λ/D);
  - a ground survey with bands outside the atmosphere's windows (below about 3200 Å, or in the strong water bands);
  - visits that need more exposure time than the schedule has.
- It prints the expected size before anything is simulated (rows per object, GB for a given dataset).

## G3. Cards for made-up surveys

- `elynx survey-cards --survey madeup/<set>/MU001 ...` uses the same code as for real surveys, measured from
  the simulated survey. Facts that were hand-entered for real surveys (aperture, site) come from the file.
- Each card has `made_up: true`, the recipe, the seed and the set name.
- add-survey writes the cards into the dataset (`A_CARDS/`), so data and cards always travel together.

## G4. `elynx_data` support

- `Catalog` finds `A_CARDS/` in each dataset and uses those cards before the built-in ones.
- `survey_sets` stores one bit per survey in a 64-bit number, so it breaks past 63 surveys. Change it to
  work with any number.
- Balancing by survey set would make thousands of groups. Add survey groups (e.g. `real` and `made_up`, or
  any card property) for `Balance(by=["survey"])`.
- `SurveySplit`: split survey labels into train, val and test (seeded), used with the object split so no
  object is in two parts. Real surveys can be kept out as an extra test.
- Card filters for loaders: keep or drop surveys by a card property (e.g. `made_up`, `site`).
- A ready-made loader `cross_survey` (train on some surveys, test on unseen ones), like the other recipes.
- The tiny test-only model from Phase 3 gives a first score: trained on made-up surveys, tested on unseen
  made-up surveys and on the real ones. This tells us whether card features carry over to new surveys.

## G5. Making the data (dataset chosen after the pilot)

- Sizes in ELYNX_TRAIN_03 (55 GB): TRUEGRID 42 GB, PHOT 13 GB, HEAD 0.2 GB. LSST is about 26% of PHOT rows.
- A pool of 40 made-up surveys with coverage 0.15 (each object seen by about 6) adds roughly 20 GB of
  PHOT and HEAD. (Update 2026-12-06: 12 surveys drawn with the default recipe add ~470 rows per object, ~10 GB per
  200k objects, so 40 would be ~35 GB; the pilot will measure it.) TRUEGRID for their bands would add roughly 5 GB *per survey*, so it is off by default:
  PHOT already holds the noiseless flux at every observation (`SIM_FLUXCAL_TRUE`).
- Run a pilot on 2 classes first; measure size and time; then the full run.
- Each survey adds about 6 HEAD columns (NOBS, NDET, TSHIFT, FIELDGROUP, ...); 40 surveys add 240, under
  the FITS limit of 999.

## Checks

- The measured depth (on the card) matches the requested depth within 0.05 mag.
- A made-up copy of DECam (its curves, visit table and camera values) gives exactly the built-in DECam's noise
  columns; the same for ZTF with its observation log.
- Computed depths are close to the published depths for LSST and DECam when given their aperture, sky and
  exposure (within about 0.3 mag; this checks the formula, not the published numbers).
- Seeded: the same recipe and seed give the same survey files.
- add-survey leaves every existing value unchanged (checksums of the old columns before and after).
- TRAIN_01 stays frozen.
- All tests, the style checks (ruff, mypy, docstrings) and the docs build pass.

## Order and pull requests

1. PR A (simulator): G1, G2, G3, with tests and docs (`docs/madeup_surveys.md`, survey and config READMEs).
2. PR B (`elynx_data`): G4, with tests, docs and the first cross-survey score on a small pilot.
3. The run (G5) after both are merged; a third short PR for the notes and changelog.

Effort: about 2 days for PR A, 1.5 days for PR B, then the run.

## Later (not in G)
- A different random survey for every object (item 5 of G). The pool with partial coverage already gives each
  object a different mix of surveys; true per-object surveys would need cards per object.
- Made-up surveys that trigger, in new datasets only.
- 2026-12-06 (babybunny): set A = make-surveys --n 40 --seed 1. Pilot on TRAIN_03 SNIIL-Nugent + SNIa-91T-Nugent (9,250
  objects). With n_groups 100 (7.8 M visits) and with --jobs 2 the run hit the 7 GB limit; fixed: n_groups default 20
  (1.6 M visits) and --jobs 1 (peak 3.8 GB). 58 min, 2,330 rows/object, 131 B/row -> ~61 GB / ~21 h for all TRAIN_03.
  TRUEGRID rebuild check exact. Cross-survey score (tiny model, 6 min GPU, 24 train / 8 val / 8 test made-up surveys,
  chance 0.5): train surveys 0.976, unseen made-up 0.82 (val 0.88), real surveys 0.61.
  User decision 2026-12-06: add set A to TRAIN_03 (on babybunny), then open PR B.
- 2026-12-07: set A added to all of TRAIN_03 (main machine night run, see NOTES): 199,852 objects, 466 M rows,
  +59 GB; synced to babybunny. Export TRAIN_03_A (template split, card band features): 160 M points after the
  window (4x the export without set A), 2.2 GB; 7.6 min / 4.5 GB on the main machine, 17.6 min / 3.9 GB on babybunny.
  All-class cross-survey score (tiny model, 20 min main GPU, 343 epochs, 2.9 GB GPU peak, same survey split as the
  pilot, chance 0.083): train surveys 0.771, val (unseen made-up) 0.48, test unseen made-up 0.317, real 0.205.
  Next (G5 follow-up): why real surveys score lower (compare card features of real vs set A; per-survey scores).

