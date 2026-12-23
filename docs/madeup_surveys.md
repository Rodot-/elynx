# Made-up surveys

A made-up survey is a survey that doesn't exist: you invent its filters, its schedule and its telescope, and elynx observes
the simulated objects with it. Training on many made-up surveys teaches a model what a survey *is* (from its survey card)
rather than which survey a light curve came from, and you can test it on made-up surveys it never saw.

A made-up survey is one YAML file with `builder: custom`. Write one by hand, or let `elynx make-surveys` draw many at
random. Then use it like any other survey: in `elynx generate`, or with `elynx add-survey` on a dataset you already have.

## Quick start

```bash
# 40 random surveys in configs/surveys/madeup/A (labels MUA001 ... MUA040), with their cards and a size estimate
elynx make-surveys --recipe default --n 40 --seed 1

# observe an existing dataset with two of them (existing data are not changed)
elynx add-survey -d $ELYNX_OUTPUT_DIR/MY_DATASET -s madeup/A/MUA001 -s madeup/A/MUA002 --jobs 4
# (each job needs up to about 4 GB with many surveys; see "Size, time and memory")

# or include them in a new dataset
elynx generate -o $ELYNX_OUTPUT_DIR/NEW --surveys rubin,ztf,madeup/A/MUA001,madeup/A/MUA002
```

Two hand-written examples are in `configs/surveys/madeup/examples/`: `ground_4m.yaml` (a 4-m ground telescope with depth
worked out from the telescope) and `space_ir.yaml` (a 1.5-m infrared space telescope with given depths).

Survey names are file names under `configs/surveys` (`madeup/A/MUA001`), or the path of any YAML file.

## How it is observed

Made-up surveys are *location free*, like DECam and Euclid: the sky position doesn't matter.

- **Coverage:** each object is observed with probability `coverage`. The others get no rows from this survey
  (field group `none`).
- **Schedule copies:** an observed object is put in one of `n_groups` copies of the schedule, so objects don't all
  share the same visit pattern. The random time shift (below) already places each object at a different point of the
  schedule, so a few copies are enough; each copy costs memory (a survey with nightly visits in every band and 100
  copies holds over a million visits).
- **Time shift:** as for the other surveys, the object's time is shifted at random into the survey's time span
  (`SIM_TSHIFT_<LABEL>` in HEAD).
- **No trigger:** made-up surveys never decide which objects are kept (the trigger), unless their file sets
  `trigger: true` or the run names them in `trigger.surveys`. With `add-survey` they never trigger.
- **No daily noiseless curves:** they write no TRUEGRID rows by default (`truegrid: false`), because those take about
  5 GB per survey in a dataset the size of ELYNX_TRAIN_03. The noiseless flux at each observation is still in PHOT
  (`SIM_FLUXCAL_TRUE`).

## The survey file

Every value has a default; only `bands` is required. A value given at the top of the file applies to every band;
a band's own entry overrides it. A per-band value can also be given at the top as a dict (`seeing: {g: 1.1, r: 1.0}`).

### Telescope and camera

| Key | Meaning | Default |
|---|---|---|
| `label` | name in the data (`SURVEY` column, `NOBS_<label>`, ...) | the file name |
| `site` | `ground` or `space` (sets the default sky) | `ground` |
| `aperture_m` | mirror diameter [m] | 1.0 |
| `obstruction` | share of the mirror area that is blocked | 0 |
| `pixel_scale` | pixel size [arcsec] | 0.25 |
| `read_noise` | electrons per pixel | 5 |
| `dark_current` | electrons per pixel per second | 0 |
| `zp_err_mag` | calibration error added to each flux error [mag] | 0.005 |
| `snr_detect` | S/N of a detection | 5 |

### Bands

Each entry under `bands` is one filter. `shape` sets the curve:

| Shape | Keys |
|---|---|
| `tophat` | `center`, `width` (at half height), `edge` (width of each soft edge; default 5% of `width`) [Angstrom] |
| `tilted` | like `tophat`, plus `edge_hi` (width of the red edge; `edge` is then the blue one) and `tilt` (throughput changes by `tilt` times the peak across the band; negative: falling towards the red) |
| `gaussian` | `center`, `width` (full width at half maximum) |
| `file` | `path` to a two-column text file (wavelength in Angstrom, throughput), relative to the data folder |
| `real` | an existing filter: `svo: CTIO/DECam.r`, `sncosmo: ztfr` or `lsst: r`; optional `shift` [Angstrom], `stretch` (about the band's mean wavelength) and `normalize: true` (scale the curve to a highest point of 1 before `peak`) |

`peak` multiplies the curve (default 0.5 for `tophat`, `tilted` and `gaussian`, 1 for `file` and `real`). The curve is
the telescope, camera and detector's throughput. On the ground, the atmosphere is added separately (see below).

### Atmosphere (ground surveys)

A ground survey can have an atmosphere: one airmass and one water vapour column, fixed for the whole survey.

```yaml
atmosphere: {airmass: 1.2, pwv_mm: 4.3}   # or leave it out (or "none"): no atmosphere
```

Each band's curve is then multiplied by the atmosphere's transmission, so the depth, zero point and saturation include
it. The transmission comes from two published models (download them once with `python scripts/fetch_atmosphere.py`):

- **Optical** (below 9500 Å): the Rubin standard atmosphere ([Rubin throughputs](#ref-rubin-throughputs)), scaled to
  the airmass. Its water vapour is fixed.
- **Near infrared** (above 10500 Å, to 5.6 µm): Gemini's ATRAN curves for Cerro Pachón ([Lord 1992](#ref-lord1992)),
  for 2.3–10 mm of water and airmass 1.0–2.0. Between 9500 and 10500 Å the two are blended.

A band whose curve already includes an atmosphere is not multiplied again: real LSST curves (`lsst:`) and SVO filters
measured on the sky (DECam, SDSS, SkyMapper, HSC, VISTA, 2MASS, Pan-STARRS). Set `includes_atmosphere: true` or `false`
on a band to say so yourself. Space surveys never have an atmosphere.

Surveys without the key, such as sets A and B (made before the atmosphere was added), have none: their curves are used
as they are. Surveys made by `elynx make-surveys` since issue #57 also record a site `latitude`.

### A different atmosphere for every visit

Real ground observations change from visit to visit, and so does the filter curve. Turn this on for one survey with
`atmosphere: {airmass: 1.2, pwv_mm: 4.3, per_visit: true}`, or for every made-up ground survey that has an atmosphere
with `atmosphere_per_visit: true` in the run file ([issue #57](https://github.com/Rodot-/elynx/issues/57)). It is off
by default. Real ground surveys can have one too (LSST, ZTF, Pan-STARRS1, DECam, ATLAS, SkyMapper, BlackGEM;
`atmosphere_per_visit_real`;
{doc}`surveys`).

- **Airmass** comes from the site's latitude (`latitude`; a survey without one gets a made-up latitude of 19–40° north
  or south, fixed by its label), the object's declination and the hour angle. The hour angle is drawn once per object
  and night, where the airmass stays below `airmass_limit` (2.0), and then follows the clock. An object that never
  rises that high is seen at transit, at most at airmass 3.
- **Water vapour** is drawn once per survey and night (log-normal around `pwv_mm`, scatter `pwv_night_sigma` = 0.4),
  with a drift of up to `pwv_drift` (10%) across the night. Every object seen that night shares it.
- **Calibration on stars:** a real pipeline calibrates each visit on stars, which removes the grey part of the
  extinction. elynx does the same with a G-type star, the Sun's CALSPEC spectrum
  ([Bohlin et al. 2014](#ref-bohlin2014); download it once with `python scripts/fetch_star_spectrum.py`). What is
  left is the colour error: at high airmass an object bluer than the star is measured a little too faint, and a
  redder one a little too bright.

The survey's fixed curve stays the standard: `SIM_FLUXCAL_TRUE` is the flux through it, and `FLUXCAL` is measured
through the visit's curve. New PHOT columns: `SIM_AIRMASS`, `SIM_PWV_MM` and `SIM_ATM_DMAG` (the colour error in
magnitudes; NaN for other surveys and for bands whose curve already includes an atmosphere). The depth isn't changed:
its scatter (`sky_scatter`) already stands for changing conditions.

How big is the colour error? On the 4-m example (`examples/ground_4m.yaml`) at airmass 2.8, a 3,000 K object reads 21
mmag brighter and a 30,000 K one 43 mmag fainter in the bluest band (4,300 Å); in the redder bands it is a few mmag.
At the survey's own conditions it is 0.

To stay fast, each band's curve at any condition is mixed from its curves at six fixed conditions (photometry is
linear in the curve), so each object needs six flux calculations per band instead of one per visit. Over all 224
ground bands of sets A and B the mix is within 0.04% of the exact flux.

Per band (or for all bands at the top of the file):

| Key | Meaning | Default |
|---|---|---|
| `seeing` | PSF full width at half maximum [arcsec] | 1.0 |
| `exptime` | exposure time [s] | 30 |
| `depth` | 5σ point-source depth of one visit [AB mag]: see below | worked out |
| `sky_mag` | sky brightness [AB mag per square arcsec] | dark sky for the site |
| `zp_per_sec` | AB mag giving 1 electron per second | worked out from the aperture and curve |
| `saturation` | AB mag above which a point source saturates | none |
| `delta_wave`, `trim_quantile` | how the curve is sampled (as in LightCurveLynx) | 10, 0.001 |

### Depth: given or worked out, never both

- **Worked out (the default):** electrons from the source (aperture, obstruction and filter curve), sky electrons from
  `sky_mag`, then the brightness where S/N = 5, counting source, sky, read and dark noise. With LSST's aperture, curves,
  seeing, exposures and read noise this gives LSST's published depths to within 0.07 mag.
- **Given:** set `depth` and leave out `sky_mag`. The sky is then chosen so that a source at `depth` has S/N = 5, as for
  the built-in DECam, Euclid and PS1.
- **Both:** if a band has `depth` *and* `sky_mag`, the depth is worked out from the telescope, and a warning is logged
  when the two disagree by more than `depth_tolerance` (0.2 mag).

The default sky is a dark ground site at zenith (LSST's ugrizy values, typical JHK) or, in space, the zodiacal light at
moderate ecliptic latitude. These are approximate; set `sky_mag` to change them.

### Schedule

| Key | Meaning | Default |
|---|---|---|
| `coverage` | share of objects observed at all | 1.0 |
| `start_mjd`, `duration_days` | time span | 60000, 1825 |
| `season_days` | observing season each year (`null`: all year) | `null` |
| `cadence_seed` | seed of the schedule | 0 |
| `seeing_scatter` | log-normal scatter of the PSF width, per exposure | 0.15 |
| `sky_scatter` | scatter of the sky brightness [mag], per exposure | 0.2 |
| `depth_scatter` | scatter of given depths [mag], per exposure | 0.2 |
| `band_gap_minutes` | time between the bands of one visit | 15 |
| `tiers` | one or more parts of the survey (below) | one tier, `main` |

Each tier has a `share` (of the observed objects), `n_groups` (schedule copies, default 20; memory grows with it), `cadence_days`,
`cadence_scatter` (relative), `weather_loss` (share of visits lost), `bands_per_visit` (`all`, or a number: that many
bands per visit, in turn), `bands` (which bands it uses), `exptime_scale` (longer or shorter exposures) and
`depth_offset` (for given depths).

**Visit table:** instead of tiers, `table:` can name a CSV or Parquet file with one row per exposure: `time` and `filter`,
and optionally `maglim`, `seeing`, `exptime`, `field_group`, and `ra`/`dec`. With `ra`/`dec` and no `field_group`, the
survey has a real sky footprint (like ZTF); otherwise it is location free. A copy of the built-in DECam or ZTF made this
way gives exactly the same noise as the original (checked by the slow tests).

## Random surveys: `elynx make-surveys`

```bash
elynx make-surveys --recipe default --n 40 --seed 1 [--out DIR] [--no-cards] [--n-objects 200000] [--window-days 600]
```

A recipe (`configs/madeup/default.yaml`) gives a range or a set of choices for everything above. Each survey is drawn
with its own random numbers, so the same seed gives the same surveys, and survey 7 is the same whether you make 10 or 40.

How the default recipe draws a survey:

- **Site and telescope:** ground (70%) or space; aperture 0.5–8 m on the ground, 0.3–3 m in space.
- **Bands:** 2–6 bands that tile part of the wavelength range (3300–10500 Å on the ground, 2000–22000 Å in space).
  Top-hats with soft edges (80%) or Gaussians; peak efficiency 0.2–0.7.
- **Image sharpness:** one seeing value per ground survey (0.6–2.5″ at 6000 Å, slowly sharper at longer wavelengths).
  In space, the PSF is 1–2 times the diffraction limit.
- **Exposures and depth:** exposures of 15–600 s. The depth is worked out from the telescope (80%), or given close to
  that value (20%).
- **Schedule:** coverage 0.05–0.3 and cadence 0.5–20 days, with seasons and weather losses on the ground. 30% of
  surveys also get a deep tier.
- **Atmosphere:** every ground survey gets one by default: an airmass of 1.0–1.6 and 2.3–10 mm of water. Give your own
  ranges with `atmosphere: {airmass: [1.0, 1.6], pwv_mm: [2.3, 10.0]}`, or turn it off with `atmosphere: none`. The
  `default` and `set_b` recipes (and the copies saved with sets A and B) say `none`, so they still draw sets A and B
  exactly; copy one and remove that line for new sets. The atmosphere is drawn with its own random numbers, so turning
  it on changes nothing about a survey except its depth and saturation.

**Impossible surveys** are drawn again, and the reasons go to `rejected.txt`:

- a given depth deeper than the telescope could reach even with no sky, read or dark noise;
- a PSF sharper than diffraction;
- a ground band with less than 90% of its light inside the atmosphere's windows;
- a visit longer than a night, or longer than the time between visits;
- a depth outside 15–30 mag.

`elynx.madeup.check_survey` runs the same checks on any survey file.

**Set B recipe** (`configs/madeup/set_b.yaml`, issue #26): the default recipe with filters closer to real ones and a
wider wavelength range, to close the gap on real surveys (see {doc}`roadmap`):

- **Shapes:** `tilted` 40%, `real` 30%, `tophat` 20%, `gaussian` 10%. Tilted bands have uneven edges and a tilt of
  up to ±0.8.
- **Real bands:** a filter from a pool of 35 real filters of *other* instruments (GALEX, Swift UVOT, Bessell, SDSS,
  SkyMapper, HSC, Gaia, VISTA, 2MASS, HST WFC3, WISE, Spitzer IRAC). None of the 7 test surveys' filters is in the
  pool, so their exact shapes stay unseen. The filter is picked among the 3 closest in wavelength, stretched towards
  the band's width (0.5–2 times) and moved to the band's centre. The curves are downloaded from SVO once.
- **Wavelengths:** space surveys reach 2000–50000 Å (set A: 22000).
- In a trial of 40 surveys, filter skew ranges from −0.48 to +0.81 (set A: ±0.0001). The real surveys' bands lie
  between −0.67 and +0.83, except LSST u (10.8, from a faint red tail).

The command writes the survey files, `recipe.yaml`, `rejected.txt` and the cards (`cards/`). It then prints a rough
size estimate, in rows per object and GB for a dataset of `--n-objects` objects. A pilot run on a few classes gives the
real size.

## Cards and provenance

Every dataset that uses a made-up survey stores, for each one:

- `A_SURVEYS/<LABEL>.yaml`: the exact survey file used. If the file under `configs/` changes later, the dataset still
  records what made it.
- `A_CARDS/<LABEL>.yaml` and `<LABEL>.curves.csv`: its survey card, with `made_up: true` and a `made_up_info` section
  (set, recipe, seed, coverage, and whether each band's depth was given or worked out). The card is measured from the
  survey exactly as it was simulated, like the cards of the real surveys.

## Size, time and memory

How many rows a made-up survey adds depends on its coverage and cadence. `make-surveys` prints an estimate for your
set; a pilot run on a few classes gives the real numbers.

Pilot (2026-12-06): set A (`--n 40 --seed 1`) added to two classes of ELYNX_TRAIN_03 (SNIIL-Nugent and
SNIa-91T-Nugent, 9,250 objects), on a 2-core machine with one job:

| | |
|---|---|
| new rows | 2,330 per object (on average 6 of the 40 surveys see an object) |
| disk | 131 bytes per new row (FITS and Parquet together); 3 GB for the pilot, about 61 GB for all 200,000 objects |
| time | 58 minutes (about 2.7 objects per second per job) |
| memory | 3.8 GB at most per job |

- **Memory:** each job holds one chunk with all its new rows and its TRUEGRID table. With many surveys, plan about
  4 GB per job (`--jobs`). Two jobs went over a 7 GB limit.
- **Schedule copies** (`n_groups`) also cost memory: with 100 copies, set A held 7.8 million visits; with 20 (the
  default) 1.6 million.
- **All of TRAIN_03** (December 2026): 466 million new rows (2,330 per object, as in the pilot), 59 GB. With 6 jobs
  on 16 cores it took about 4.7 hours (8 hours of CPU time).
- **Set B on all of TRAIN_03** (December 2026): 365 million new rows (1,825 per object), about 48 GB. With 5 jobs
  on 16 cores it took 4.4 hours; one class (SLSN-I) needs more than 7 GB per job.
- **A few surveys make most of the rows:** surveys that visit almost every night in every band. The four largest of
  set A make half of its rows.

## Limits

- The sky table and the seeing model are simple and approximate (see above).
- PSF, sky and depth scatter are drawn per exposure, not per night, so the bands of one visit don't share their
  conditions.
- Each made-up survey is the same for every object it observes. A different random survey for every object is a
  possible later step.
- All set A filters are symmetric, and all are bluer than 1.9 micron. A model trained only on set A meets lopsided
  real filters and JWST's infrared bands as something new; this explains much of the lower score on real surveys
  (see {doc}`roadmap`). The set B recipe adds lopsided and real-like filters and reaches 5 micron.
  `elynx_data.checks.card_coverage` shows which card features of a survey lie outside what training saw.
