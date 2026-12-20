# Spectra (4MOST)

elynx can give objects a **classification spectrum**, as the 4MOST Time-Domain Extragalactic Survey (TiDES) will
take them for LSST transients ([Frohmaier et al. 2025](#ref-frohmaier2025)). It is off by default. Turn it on with
a `spectra:` section in a run file (the training run file has `spectra: {}`), or add spectra to an existing dataset
with `elynx add-spectra` (below).

## Which objects get one

1. **4MOST can see it:** Dec < +5° and more than 15° from the Galactic plane (`dec_max`, `b_min`), as for host
   redshifts ({doc}`hosts`).
2. **TiDES picks it** (TiDES-Live, Frohmaier et al. 2025, Sec. 3.5). In LSST's g, r, i and z data
   (`survey`, `bands`), the object has been detected above 5σ in at least 3 bands over at least 2 nights (`nsigma`,
   `nbands`, `nnights`), and the observation that completes this is brighter than 22.5 mag (`mag_limit`). It then
   waits in the 4MOST queue for 4 days (`queue_days`). Each later LSST observation brighter than 22.5 mag, made
   while it is still waiting, adds 4 more days to its time in the queue: TiDES's wording, "extending its expiry
   date by an additional four days" (`queue_extend: add`). With `queue_extend: renew` it stays only until 4 days
   after that observation; this gives fewer and earlier spectra (trial below). Every observation counts, so two
   bright LSST visits in one night add 8 days.
3. **4MOST comes by while it waits.** 4MOST doesn't point at single targets; it observes whatever is in the field
   it visits. With `visits: random` (default), visits to the object's field come at random times, on average 14
   days apart (`visit_gap_days`). If the first one after the object was picked falls after its queue ends, it gets
   no spectrum. TiDES gives no revisit rate; 14 days is our choice, checked against when TiDES's own simulation
   takes SN Ia spectra (see the trial below). With `visits: all`, every picked object is observed 2 days after it
   was picked (`delay_days`), or when its queue ends if that is sooner: useful for training sets.

Each object gets at most one spectrum: TiDES doesn't combine live spectra from different nights.

## The spectrum

- **Model:** the class's model spectrum at the time of the observation (with lensed images added up, for lensed
  classes), in observed wavelengths. Outside the model's wavelength range the transient's flux is zero;
  `SIM_SPEC_WAVE_MIN` and `SIM_SPEC_WAVE_MAX` give the range it covers.
- **Instrument and noise:** SNANA's public 4MOST table (`spectrograph_tables/4MOST_SPECTROGRAPH.DAT` in SNANA's
  data, Kessler 2025; `scripts/fetch_sndata_root.py` unpacks it): 287 bins of 15 Å from 3,900 to 8,205 Å,
  resolution about 5,000, and the signal-to-noise at r = 18 and 22 for 20, 60 and 120 minute exposures.
  LightCurveLynx's `Spectrograph` bins the spectrum and its `PoissonSpectrographNoiseModel` adds noise for a
  2,700 s exposure (`exptime`), TiDES's typical one (their Fig. 3: seeing 0.8", airmass 1.4, grey time).
- **Host light** (`host_light`, on by default; needs host spectra, `hosts: {sed: true}`): the host's spectrum
  ({doc}`hosts`) times the share of its light that falls into a 1.45" fibre ([de Jong et al.
  2019](#ref-dejong2019)) centred on the transient. As for host noise, the host is a round exponential disk with its
  half-light radius, and 0.8" seeing blurs it. Because SNANA's table is for point sources, that share is divided by
  the share a point source puts into the fibre (0.90). `SIM_SPEC_HOSTSHARE` stores the result: multiply the
  host's total flux by it.
- **Quality:** `SPEC_SNR15` is the mean expected signal-to-noise per 15 Å bin over 4,500–8,000 Å, TiDES's measure
  (Sec. 4.2). TiDES counts a spectrum as classifiable at 5 or more (3 for "probable" classifications). Every
  spectrum is kept, whatever its quality.
- **Redshift:** a classifiable spectrum (`snr_classify`, 5) gives `SPEC_Z`, the true redshift with an error of
  0.005 (1 + z) (`specz_err`), typical of redshifts from supernova features. If the host has no spec-z, it becomes
  the object's redshift (`REDSHIFT_FINAL_SOURCE = specz_sn` with `hosts: {safe_columns: true}`).
- **Own random numbers:** the spectra use their own random numbers, so turning them on changes nothing else in a
  run (apart from redshifts taken from spectra).

## Calibration trial

On 300 objects per class of TRAIN_03_dev (10,401 objects), random visits 14 days apart on average:

| | `queue_extend: add` (default) | `renew` |
|---|---|---|
| Picked by TiDES (steps 1 and 2) | 16% | 16% |
| Got a spectrum | 8.3% | 5.1% |
| Classifiable (S/N per 15 Å ≥ 5) | 6.1% | 3.8% |
| SN Ia (SALT3) spectrum phase, quartiles [rest-frame days from peak] | +0.4, +4.9, +15.8 | −1.8, +0.7, +3.0 |

TiDES's own simulation takes SN Ia spectra most often about a week after peak (Frohmaier et al. 2025, Fig. 7),
closer to `add`. The visit gap mostly changes how many objects get a spectrum, not when: the queue limits how late
a spectrum can come. The median S/N per 15 Å is 8.8, and the fibre holds a median 19% of the host's light. Our
objects are picked a little later than TiDES says (about at peak rather than mostly before it), which comes from the
LSST cadence and the 3-band, 2-night rule. Only about 25 SN Ia spectra per model went into the phases, so they are
rough.

## Files and columns

Spectra are stored as `parquet/<stem>_SPEC.parquet`, one row per spectrum, Parquet only (see
{doc}`output_format`). Fluxes are f_λ in erg/s/cm²/Å, one value per bin; the bin edges are in the file's metadata.

```python
import numpy as np

from elynx.spectra import read_spectra

spectra, meta = read_spectra("ELYNX_X/ELYNX_X_SNIa-SALT3/parquet/ELYNX_X_SNIa-SALT3-0001_SPEC.parquet")
wave = (np.array(meta["wave_min"]) + np.array(meta["wave_max"])) / 2
flux, err = spectra["FLUX"].iloc[0], spectra["FLUXERR"].iloc[0]
```

| Column | Meaning |
|---|---|
| `FLUX`, `FLUXERR` | the observed spectrum (transient plus host light) and its error |
| `SIM_FLUX_TRUE` | the transient's noiseless spectrum |
| `SIM_FLUX_HOST` | the host light in the fibre, noiseless |
| `MJD`, `EXPTIME` | time of the spectrum and exposure [s] |

Every object in a run with spectra also gets these HEAD columns (-9 when not applicable):

| Column | Meaning |
|---|---|
| `SIM_SPEC_QUEUED` | 1 if TiDES picked it (steps 1 and 2 above), whether or not 4MOST came |
| `SIM_SPEC_MJD_QUEUE` | when it was picked |
| `SPEC_MJD`, `SPEC_SNR15` | when the spectrum was taken, and its quality |
| `SPEC_Z`, `SPEC_Z_ERR` | the redshift from a classifiable spectrum |
| `SIM_SPEC_PHASE` | rest-frame days from `SIM_PEAKMJD` |
| `SIM_SPEC_WAVE_MIN`, `SIM_SPEC_WAVE_MAX` | observed wavelengths the model covers |
| `SIM_SPEC_HOSTSHARE` | host light share in the fibre (see above) |

## Adding spectra to an existing dataset

```bash
elynx add-spectra -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev --jobs 2            # defaults
elynx add-spectra -d ... -c configs/runs/training.yaml --visits all --seed 1   # a run file's spectra: section
```

Each object's model is rebuilt from its HEAD values, the way `elynx add-survey` does it, so the spectra are those
a new run would make (with different random numbers). Light curves and all other values stay as they are: by
default even the redshift does; `--set-redshift` lets a classifiable spectrum replace it where the host has no
spec-z. Running it again replaces the spectra. `elynx subset` keeps the spectra of the objects it keeps.

## Settings

All settings of the `spectra:` section, with their defaults (`elynx.spectra.SPECTRA_DEFAULTS`):
`table` (the SNANA file, relative to `ELYNX_DATA_DIR`), `survey: LSST`, `bands: [g, r, i, z]`, `nsigma: 5`,
`nbands: 3`, `nnights: 2`, `mag_limit: 22.5`, `queue_days: 4`, `queue_extend: add`, `visits: random`, `visit_gap_days: 14`,
`delay_days: 2`, `exptime: 2700`, `dec_max: 5`, `b_min: 15`, `host_light: true`, `fibre_diameter: 1.45`,
`seeing: 0.8`, `snr_wave: [4500, 8000]`, `snr_classify: 5`, `specz: true`, `specz_err: 0.005`.

## Not done yet

- **One instrument:** only 4MOST, and only its live-transient spectra. SNANA's data also has tables for Gemini,
  SOAR and the Roman prism, which the same code could use.
- **Fixed conditions:** every spectrum has the same exposure, seeing and airmass (those of the table).
- **No 4MOST schedule:** visits are random, not 4MOST's real pointing plan; TiDES's DDF fields get no extra
  visits here.
- **Host spec-z from 4MOST** is a separate rule ({doc}`hosts`); a host spectrum isn't simulated.
- **ELAsTiCC's 4MOST files** (host redshift and classification efficiency) aren't public; issue #135.
