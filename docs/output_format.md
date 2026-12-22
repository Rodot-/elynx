# Output format

## Directory layout

The layout mirrors the ELAsTiCC2 training sample.  The dataset directory is given with
`--output-dir`; `GENVERSION` is its name by default (e.g. `ELYNX_TRAIN_02`) and `MODEL` the class
name (e.g. `SNIa-SALT3`).

```text
<output-dir>/                       (= <GENVERSION>)
├── A_FORMAT.TXT                    column reference (plain text, also shown below)
├── A_MODEL_SUMMARY.TXT             objects generated / written, efficiency, z range, run time, RUN_ID, APPENDED
├── A_MODEL_SUMMARY.json            same, machine readable (merged across runs)
├── A_DATASET.json                  creation date, config fingerprint, SNID blocks, list of runs
├── A_HISTORY.TXT                   run log (create / overwrite / append / resume)
├── A_RECIPE.yaml, A_RECIPE_FILES/  every step that made the dataset, to repeat it (see Datasets)
├── classid_gentype_map.csv         MODEL -> GENTYPE -> ELAsTiCC2 classId
├── A_SURVEYS/<LABEL>.yaml          made-up surveys only: the exact survey file used
├── A_CARDS/<LABEL>.{yaml,curves.csv}  made-up surveys only: their survey cards (read by elynx_data)
├── HOSTIMG/                        only after `elynx add-host-images`: host-galaxy pictures (see below)
└── <GENVERSION>_<MODEL>/
    ├── <GENVERSION>_<MODEL>-0001_HEAD.FITS.gz       one row per object
    ├── <GENVERSION>_<MODEL>-0001_PHOT.FITS.gz       one row per observation
    ├── <GENVERSION>_<MODEL>-0001_TRUEGRID.FITS.gz   half-day noiseless model fluxes
    ├── ...                                          chunks -0002, -0003, ... (1000 objects each)
    ├── <GENVERSION>_<MODEL>.DUMP                    truth table (SNANA DUMP style)
    ├── <GENVERSION>_<MODEL>.LIST                    list of HEAD files
    ├── <GENVERSION>_<MODEL>.README                  model, inputs and full run configuration (JSON)
    └── parquet/
        ├── <GENVERSION>_<MODEL>-0001_{HEAD,PHOT,TRUEGRID}.parquet
        ├── <GENVERSION>_<MODEL>-0001_HOSTSED.parquet    only with host spectra: each object's host spectrum
        └── <GENVERSION>_<MODEL>-0001_SPEC.parquet       only with spectra: 4MOST spectra, one row each ({doc}`spectra`)
```

Made-up surveys (see {doc}`madeup_surveys`) appear like any other survey: their label in `SURVEY`, their bands in
`BAND`, and `NOBS_/NDET_/TRIGGER_/SIM_TSHIFT_/SIM_FIELDGROUP_<LABEL>` in HEAD. By default they have no TRUEGRID rows.

The FITS and Parquet files contain the same information.  The Parquet PHOT table has an `SNID`
column and no `-777` separator rows; the FITS PHOT table follows the SNANA convention described
below.

## HOSTIMG (host-galaxy pictures)

Written by `elynx add-host-images` (see {doc}`host_images`); nothing else in the dataset changes. Its `README`
describes every column.

| File | What it holds |
|---|---|
| `hosts.parquet` | one row per host galaxy (`HOST_INDEX` = row in the stamp files): `HOSTGAL_OBJID`, the host library's position, size, redshift and u…Ks magnitudes, `GALSIM_INDEX` and `MATCH` (`exact` / `lookalike`), `DILATE`, `HST_R50`, `PIXEL_SCALE_ARCSEC` and `REF_PSF_FWHM_ARCSEC` of the stamps, `STAMP_SUM_HST/SERSIC`, `SERSIC_FROM` (`fit` / `size`) |
| `objects.parquet` | one row per object: `CLASS`, `SNID`, `HOST_INDEX` (-1 = no host), `SCALE` (size factor to the object's redshift), `DMAG` (magnitude shift), `OFFSET_EAST/NORTH` [arcsec], `ANGLE_DEG` (turn of the picture), `FIT_HST/FIT_SERSIC` (light at the object relative to the peak) |
| `stamps_hst.npy`, `stamps_sersic.npy` | float16 (hosts, 128, 128); rows grow to the north, columns to the east; maximum scaled to 1 |
| `HOSTIMG.json` | settings, counts and timing |
| `bulge_share.npy`, `bulge.parquet`, `bulge_sed.npy`, `BULGE.json` | colour gradients (also `elynx add-host-images --bulge-only`): float16 (hosts, 128, 128) bulge share of the light per stamp pixel; per host `HAS_BULGE`, `BULGE_FRAC_F814W`, `BULGE_SUM_HST/SERSIC`; float32 (objects, wavelengths) bulge spectra [µJy] on the host-spectrum wavelengths (only with host spectra); settings and wavelengths |
| `real_<survey>.npy` / `.mask.npy` / `.parquet` / `.json` | only after `elynx add-real-host-images`: real survey stamps of each host (float16 (hosts, bands, 64, 64), peak scaled to 1), bad-pixel bits, and per host and band `HAS_IMAGE`, `PEAK_NJY`, `SIGMA_NJY`, `SIGMA_BG_NJY`, `PSF_FWHM_ARCSEC`, `CENTRE_X/Y` (host position in pixels), `EDGE_PIXELS`, `CENTRE_BAD`, `TILE`, `APER6_FLUX_NJY`, `TILE_ZP_OFFSET` |

## Conventions

* **Flux units.**  `FLUXCAL` uses zero point 27.5: `mag = 27.5 - 2.5 log10(FLUXCAL)`.
  One FLUXCAL unit is 36.31 nJy.
* **Time.**  `MJD` is on the common time axis of the reference survey (Rubin by default).  Each
  survey's own calendar date is `MJD_NATIVE = MJD + SIM_TSHIFT_<SURVEY>`.
* **Surveys.**  `SURVEY` is one of `LSST`, `ZTF`, `PS1`, `ROMAN`, `EUCLID`, `DECAM`, `JWST`; `BAND` is the
  filter name within that survey (`u g r i z y`; `g r i`; `g r i z y`;
  `F062 F087 F106 F129 F158 F184`; `VIS Y J H`; `g r i z Y`; `F070W ... F444W`).  JWST rows are follow-up
  observations (`MJD_NATIVE = MJD`).
* **Provenance.**  FITS headers and Parquet metadata carry `ELYNXVER`, `ELYNXGIT`, `RUN_ID`,
  `RUN_DATE`, `APPENDED` (plus the append date for appended files); see {doc}`datasets`.
* **SNANA pointers.**  In the FITS files `PTROBS_MIN` / `PTROBS_MAX` give the first and last
  (1-indexed) PHOT row of each object, and a row with `MJD = -777` ends each light curve.
* **Missing values** are `-9` (redshifts) or `-999` (host properties).

## HEAD table (one row per object)

| Column | Description |
|---|---|
| `SNID` | object identifier (string) |
| `RA`, `DEC` | transient position [deg] |
| `PTROBS_MIN`, `PTROBS_MAX` | first / last PHOT row of the object (FITS, 1-indexed) |
| `MWEBV`, `MWEBV_ERR` | Milky Way E(B-V) (SFD98 x 0.86) and 16% uncertainty |
| `REDSHIFT_HELIO`, `REDSHIFT_HELIO_ERR` | best redshift: host spec-z if available, else host photo-z |
| `REDSHIFT_FINAL`, `REDSHIFT_FINAL_ERR` | same as `REDSHIFT_HELIO` (no CMB correction) |
| `VPEC` | peculiar-velocity correction for users (0: none given) |
| `SIM_HOSTGAL_PSFFLUXCAL` (PHOT) | host light inside the PSF at the transient [FLUXCAL]; only in datasets made with `host_noise` ({doc}`hosts`) |
| `SIM_AIRMASS`, `SIM_PWV_MM`, `SIM_ATM_DMAG` (PHOT) | the visit's airmass and water vapour [mm], and the colour error it gave after calibration on a G star [mag]; only in datasets made with a per-visit atmosphere ({doc}`madeup_surveys`), NaN for other rows |
| `SIM_SEDEXT` (PHOT) | share of the band past the model's red edge at the object's redshift (0: inside the model; 1: all from the tail); only in datasets made with `sed_extension` ({ref}`sed-extension`) |
| `SIM_LENSDMU` | weak-lensing magnitude shift, −2.5 log10(magnification); only in datasets made with `weak_lensing` |
| `SIM_VPEC` | true line-of-sight peculiar velocity [km/s]; only in datasets made with `peculiar_velocity` |
| `HOSTGAL_OBJID` | COSMOS2020 id of the host (-999 if hostless) |
| `HOSTGAL_RA`, `HOSTGAL_DEC` | host centre [deg] |
| `HOSTGAL_SNSEP` | transient-host separation [arcsec] |
| `HOSTGAL_DDLR` | separation in units of the host half-light radius |
| `HOSTGAL_SPECZ`, `HOSTGAL_SPECZ_ERR` | host spectroscopic redshift (-9 if none) |
| `SIM_SPEC_QUEUED`, `SPEC_MJD`, `SPEC_SNR15`, `SPEC_Z`, ... | with `spectra:` (or `elynx add-spectra`): the object's 4MOST spectrum; see {doc}`spectra` |
| `SIM_SPECZ_SELECTED` | with `hosts.specz.model: tides`: 1 if the host was picked for a 4MOST redshift (in the footprint and the light curve passed; see {doc}`hosts`) |
| `SIM_PEAKMAG_LSST_i`, `SIM_LSST_DDF`, `SIM_SPEC_CONFIRMED` | with `hosts.specz.model: elasticc` (or `elynx add-specz`): true LSST i-band peak magnitude, 1 if in an LSST deep field, 1 if the transient was classified from its own spectrum (its redshift then has `REDSHIFT_FINAL_SOURCE = specz_confirmed`); see {doc}`hosts` |
| `HOSTGAL_PHOTOZ`, `HOSTGAL_PHOTOZ_ERR` | host photometric redshift and error |
| `HOSTGAL_MAG_[ugrizY]`, `HOSTGAL_MAGERR_[ugrizY]` | host AB magnitudes at the transient redshift |
| `HOSTGAL_LOGMASS`, `HOSTGAL_LOGSFR` | host log stellar mass [Msun] and log SFR [Msun/yr] |
| `HOSTGAL_NMATCH`, `HOSTGAL_NMATCH2` | number of matched hosts (1, or 0 if hostless) |
| `HOSTGAL_ZTRUE_LIB` | redshift of the library galaxy used as host |
| `SIM_HOSTLESS` | 1 if reported without a host (only with `hosts.class_models`; {doc}`hosts`) |
| `SIM_HOST_TRUE_OBJID` | true host's COSMOS2020 id, also for hostless objects (`class_models` only) |
| `SIM_HOST_LOGMASS`, `SIM_HOST_LOGSSFR`, `SIM_HOST_LOGOH` | true host's log stellar mass, log sSFR [1/yr] and 12 + log(O/H) (`class_models` only) |
| `SIM_HOST_RE_PLACE` | half-light radius [arcsec] the host offset was drawn with (`class_models` only) |
| `SIM_TYPE_INDEX` | ELAsTiCC2 GENTYPE (e.g. 10 = SNIa-SALT3) |
| `SIM_CLASSID` | ELAsTiCC2 taxonomy class id (e.g. 2222 = Ia) |
| `SIM_TYPE_NAME` | model name |
| `SIM_REDSHIFT_CMB` | true redshift |
| `SIM_DLMU` | true distance modulus (without weak lensing) |
| `SIM_MWEBV` | true Milky Way E(B-V) |
| `SIM_T0` | model reference time (SALT3: B-band peak; templates: phase 0) |
| `SIM_PEAKMJD` | rest-frame B-band peak MJD |
| `SIM_<par>` | class-specific true parameters, e.g. `SIM_x1`, `SIM_c`, `SIM_x0`, `SIM_mB` (SALT3); `SIM_selected_template`, `SIM_mag_offset`, `SIM_peak_absmag_B`, `SIM_host_ebv` (and `SIM_host_rv` when $R_V$ is drawn per object) and the template's physical parameters (template classes) |
| `MJD_TRIGGER` | MJD at which the trigger condition was met (GW-found classes such as KN-GW: the merger time) |
| `MJD_DETECT_FIRST`, `MJD_DETECT_LAST` | first / last detection in any survey (NaN for a GW-found object with no optical detection) |
| `NOBS` | number of observations in PHOT (all surveys) |
| `NOBS_<S>`, `NDET_<S>` | observations and detections per survey `S` |
| `TRIGGER_<S>` | 1 if survey `S` alone satisfies the trigger condition; `TRIGGER_GW` = 1 for GW-found classes (KN-GW) |
| `SIM_GW_SNR` | GW-found classes: gravitational-wave signal-to-noise ratio of the merger ({ref}`model-kn-gw`) |
| `SIM_TSHIFT_<S>` | time shift: `MJD_NATIVE = MJD + SIM_TSHIFT_<S>` |
| `FOLLOWUP_<S>` | 1 if follow-up survey `S` (JWST, Swift, LSST_TOO) observed the object |
| `SIM_RATE_WEIGHT` | p_rate(z)/p_generated(z): 1 for rate-based z, the reweighting factor for uniform z |
| `SIM_RUN_ID` | run that produced the object (see `A_HISTORY.TXT`) |
| `SIM_lens_*` | lensed classes: number of images, total and per-image magnification, delays [d] |
| `SIM_NBOGUS_<S>` | number of false detections on the object at survey S (only with false detections, {doc}`simulation`) |
| `SIM_FIELDGROUP_<S>` | tier of a location-free survey (Roman: `wide`/`deep`; Euclid: `wide_NNNNN`/`deep`/`none`; DECam: `sn_<field>`/`wide_<k>`/`none`) |

## PHOT table (one row per observation)

| Column | Description |
|---|---|
| `MJD` | observation time on the common time axis (`-777` = end of light curve in FITS) |
| `MJD_NATIVE` | observation time on the survey's own calendar |
| `SURVEY`, `BAND` | survey and filter |
| `PHOTFLAG` | bit mask: 4096 detection (S/N >= 5, or drawn from the survey's detection efficiency), 2048 first detection (so 6144), 1024 saturated |
| `SIM_DETECT_PROB` | detection probability of the point, only in datasets where a survey has a detection efficiency (NaN for surveys with the hard cut) |
| `SIM_BOGUS` | false detection on this point: 0 none, 1 detected only because of it, 2 on a point detected anyway; only in datasets made with false detections ({doc}`simulation`) |
| `FLUXCAL`, `FLUXCALERR` | measured (noisy) flux and its uncertainty |
| `SIM_FLUXCAL_TRUE` | noiseless model flux at this observation (includes Milky Way and host dust) |
| `SIM_MAGOBS` | true model AB magnitude (99 if the true flux is <= 0) |
| `PSF_SIG1` | PSF Gaussian sigma [pixels] |
| `SKY_SIG` | sky noise per pixel [electrons] |
| `ZEROPT` | AB magnitude producing one electron in the exposure |
| `EXPTIME` | exposure time [seconds], from the survey's schedule. Only in datasets made with elynx 0.3.0 or later; TRAIN_01-03 and DEV_TRAINING do not have it |
| `SIM_FLUXCALERR_UNCORR` | the error before the uncle-val correction, in FLUXCAL units. Only in datasets made with the uncle-val noise model and `store_uncorrected: true` (see {doc}`surveys`); empty for surveys that don't use it |
| `SNID` | object id (Parquet only) |

## TRUEGRID table (one row per object, survey and band)

The noiseless model flux on a regular 0.5-day grid that spans the light curve (first to last
kept observation, all surveys), in every filter of every survey whose rest-frame wavelength range
is covered by the model.

| Column | Description |
|---|---|
| `SNID`, `SURVEY`, `BAND` | object, survey and filter |
| `MJD_START`, `MJD_STEP`, `NGRID` | grid times are `MJD_START + MJD_STEP * k` for `k = 0 ... NGRID-1` |
| `SIM_FLUXCAL_TRUE` | array of `NGRID` noiseless fluxes (FITS variable-length column) |

To get one row per grid time:

```python
import pandas as pd
from elynx.io import expand_grid

grid = pd.read_parquet(".../parquet/ELYNX_TRAIN_01_SNIa-SALT3-0001_TRUEGRID.parquet")
long = expand_grid(grid)          # columns: SNID, SURVEY, BAND, MJD, SIM_FLUXCAL_TRUE
```

## DUMP file

Plain-text truth table (`VARNAMES:` header, one `SN:` line per object) with the main HEAD
columns and every `SIM_*`, `NOBS_*`, `NDET_*` and `TRIGGER_*` column.

## Differences from ELAsTiCC

* PHOT contains several surveys (`SURVEY` column) and the extra truth columns.
* Run provenance (`A_DATASET.json`, `A_HISTORY.TXT`, `SIM_RUN_ID`, header keys) is new.
* The TRUEGRID files and Parquet copies are new.
* No AVRO alert stream is produced.

## A_FORMAT.TXT

The plain-text column reference written into every dataset:

```{literalinclude} ../src/elynx/output_format.txt
:language: text
```
