# elynx

**elynx** generates an [ELAsTiCC](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/)-like
dataset of simulated transient light curves with
[LightCurveLynx](https://lightcurvelynx.readthedocs.io/), extended to eight surveys and with
full truth information:

* every object is observed by **Rubin (LSST)**, **ZTF**, **Pan-STARRS1**, **Roman**,
  **Euclid** and **DECam**, each with its own cadence and noise properties, plus **JWST** NIRCam follow-up after
  the LSST trigger;
* redshifts follow each class's **volumetric rate** (`R(z)/(1+z) dV/dz`, default) or are
  **uniform**, up to 4 (truncated at each class's a-priori detectability limit); class sizes follow
  the relative expected observed rates (default) or are fixed;
* the **noiseless model flux** is given at every observation, and on a **0.5-day grid** over the
  whole light curve in every filter of every survey;
* objects are kept if **LSST** detects them (ELAsTiCC-like selection; configurable);
* outputs follow the ELAsTiCC2 training-sample layout (SNANA `HEAD`/`PHOT` FITS), plus Parquet.

40 transient classes are available: the 21 ELAsTiCC2 transient models, 11 model variants
(SALT2, BayeSN, Hsiao and Nugent templates, lensed SNe Ia) and 8 redback classes; see {doc}`classes`.

Datasets: **ELYNX_TRAIN_01** (21 ELAsTiCC2 classes x 10,000, uniform z, 4 surveys),
**ELYNX_TRAIN_02** (32 classes, rate-based z and class sizes, 6 surveys; DECam added later) and
**ELYNX_TRAIN_03** (40 classes, 7 surveys, new objects); see {doc}`datasets`.  Check {doc}`known_bugs` before using them.

```{toctree}
:maxdepth: 2
:caption: User guide

quickstart
installation
data
configuration
cli
datasets
madeup_surveys
host_images
training_data
sharing
```

```{toctree}
:maxdepth: 2
:caption: Tutorials

tutorials/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

surveys
classes
rates
simulation
output_format
validation
limitations
known_bugs
roadmap
references
changelog
api
```
