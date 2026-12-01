# elynx

**elynx** generates an [ELAsTiCC](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/)-like
dataset of simulated transient light curves with
[LightCurveLynx](https://lightcurvelynx.readthedocs.io/), extended to four surveys and with
full truth information:

* every object is observed by **Rubin (LSST)**, **ZTF**, **Pan-STARRS1** and **Roman**, each
  with its own cadence and noise properties;
* redshifts are drawn **uniformly in 0 < z < 4** (truncated at each class's a-priori
  detectability limit);
* the **noiseless model flux** is given at every observation, and on a **0.5-day grid** over the
  whole light curve in every filter of every survey;
* objects are kept if **LSST** detects them (ELAsTiCC-like selection; configurable);
* outputs follow the ELAsTiCC2 training-sample layout (SNANA `HEAD`/`PHOT` FITS), plus Parquet.

21 transient classes are available (the ELAsTiCC2 transient models); see {doc}`classes`.

```{toctree}
:maxdepth: 2
:caption: User guide

quickstart
installation
data
configuration
cli
```

```{toctree}
:maxdepth: 2
:caption: Reference

surveys
classes
simulation
output_format
validation
limitations
api
```
