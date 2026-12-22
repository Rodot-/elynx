# Introduction

**elynx** makes large, realistic training sets of simulated transient light curves: supernovae, kilonovae, tidal
disruption events and other objects that brighten and fade in the night sky. It is modelled on the
[ELAsTiCC](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/) challenge and built on
[LightCurveLynx](https://lightcurvelynx.readthedocs.io/). The difference is that every object is seen by **many
surveys at once**, each with its own filters, schedule and noise: Rubin (LSST), ZTF, Pan-STARRS1, DECam, Roman, Euclid,
JWST and Swift, plus any number of **made-up surveys**. The reason is that the next generation of classifiers and
foundation models will have to work across surveys, but real data never shows the same object to every telescope, and
real labels are few. A simulation can show the same object to all of them, and it keeps the full truth: the class,
the redshift, the noiseless light curve and the host galaxy. elynx is meant for training and testing models that
classify transients, estimate redshifts, fill in or forecast light curves, or learn from several surveys together. It
is also meant for checking how well a model trained on some surveys carries over to others.

## Getting Started

New to elynx? These pages, in this order, get you from installation to your first training batch:

| Page | What it covers |
|---|---|
| {doc}`installation` | Installing both packages, and the folder settings for inputs and outputs |
| {doc}`data` | Downloading the input data (survey schedules, models, host galaxies) |
| {doc}`quickstart` | The main commands, from a small test run to a full dataset |
| {doc}`tutorials/index` | Notebooks with plots: a first dataset, noise, training data, made-up surveys, host images |
| {doc}`configuration` | Run files and every setting |
| {doc}`cli` | Every command and its options |
| {doc}`datasets` | The development datasets (TRAIN_01 to TRAIN_03_dev), run modes and provenance |
| {doc}`training_data` | `elynx_data`: from a dataset to PyTorch batches |

## About

**Light curves with their truth.** Each object gets observations in every survey that would see it, with realistic
cadence, depth, noise and saturation, and the noiseless model flux at every observation and on a fine time grid. The
outputs follow the ELAsTiCC2 training-sample layout (SNANA `HEAD`/`PHOT` FITS) and are also written as Parquet.

```{figure} _static/intro/light_curve.png
:width: 100%
:alt: One simulated Type Ia supernova observed by LSST, ZTF, Pan-STARRS1 and a made-up survey

One simulated Type Ia supernova as LSST, ZTF, Pan-STARRS1 and one made-up survey see it. Points are observations;
lines are the noiseless flux the simulation stores.
```

**Joint photometry from several surveys.** Because every survey observes the same simulated object, their points can
be put on one time axis. All fluxes share one zero point, so they can be compared directly.

```{figure} _static/intro/joint_lsst_ztf.png
:width: 100%
:alt: A nearby Type Ia supernova observed by LSST and ZTF on one time axis

A nearby Type Ia supernova (z = 0.05) seen by LSST (filled circles) and ZTF (open squares) together. ZTF fills the
gaps in LSST's schedule around the peak.
```

```{figure} _static/intro/joint_roman_jwst.png
:width: 100%
:alt: A superluminous supernova at redshift 1.96 observed by Roman and JWST on one time axis

A superluminous supernova at z = 1.96, far too faint for the ground, seen by Roman (filled circles) and by JWST's
follow-up after the LSST trigger (open squares). The colour shows each band's wavelength.
```

**50 classes of transients**, from the 21 ELAsTiCC2 models plus template and model variants and 11 redback classes
(see {doc}`classes`). Redshifts follow each class's volumetric rate, and class sizes follow the expected observed
rates, or both can be set by hand (see {doc}`rates`). Objects are kept when LSST detects them, as in ELAsTiCC
(KN-GW: when gravitational-wave detectors see the merger).

```{figure} _static/intro/classes.png
:width: 85%
:alt: Number of objects per class in ELYNX_TRAIN_03

Objects per class in ELYNX_TRAIN_03. Common classes such as normal Type II and Type Ia supernovae have tens of
thousands of objects; rare ones such as kilonovae have 100.
```

**Real and made-up surveys.** The eleven real surveys come with "survey cards" that list their filter curves, depths,
image sharpness and pixel sizes, so a model can be told which survey it is looking at. `elynx make-surveys` draws any
number of physically possible made-up surveys, with their own filters, schedules and telescopes, and
`elynx add-survey` adds them to an existing dataset without changing it (see {doc}`madeup_surveys`).

```{figure} _static/intro/filters_real.png
:width: 100%
:alt: Filter curves of the eleven real surveys, one panel per survey

Filter curves of the eleven real surveys, one panel each. Colour runs from blue to red within each survey.
```

```{figure} _static/intro/filters_madeup.png
:width: 100%
:alt: Filter curves of eight made-up surveys, one panel per survey

Filter curves of eight of the 80 made-up surveys in ELYNX_TRAIN_03: set A (MUA) uses smooth box and bell shapes,
set B (MUB) adds lopsided and real-like filters and reaches 5 micron.
```

**Host galaxies.** Every object has a host galaxy from the COSMOS2020 catalogue, with its brightness, colours and
redshift. `elynx add-host-images` adds a picture of each host, from Hubble images, which `elynx_data` turns into the
images any survey would take. Real survey cut-outs from the Legacy Surveys, Pan-STARRS1, SDSS, ZTF and JWST
(COSMOS-Web) can be added too (see {doc}`host_images`).

```{figure} _static/intro/hosts.png
:width: 85%
:alt: Host galaxies of four objects in Hubble, simulated LSST and Euclid images, and real Legacy Surveys images

Host galaxies of four objects: the Hubble picture, the same galaxy drawn as LSST and Euclid would see it, and the real
Legacy Surveys image.
```

**From a dataset to a model.** The `elynx_data` package turns datasets into PyTorch batches: splits that keep a class
template or a survey out of training, balancing, survey cards as model inputs, targets such as the class, redshift,
noiseless curve or hidden points, augmentations, and several views of each object for self-supervised training (see
{doc}`training_data`). Datasets can be checked, exported for LSDB and packed for Zenodo (see {doc}`sharing`).

### Limitations

elynx is a simulation, and it simplifies in places. Some survey schedules are synthetic. Host light isn't added to
the photometry. Where a transient sits in its host is the same for every class. When and in which bands an object is
observed gives away part of its class. Made-up surveys don't yet cover every kind of real filter. The full list, with
the reasons, is in {doc}`limitations`. Bugs in the code or in the finished datasets, and what to do about them, are in
{doc}`known_bugs`; check it before using a dataset. The checks the datasets passed are in {doc}`validation`, and what
is planned next is in {doc}`roadmap`.

## Contributing

Contributions are welcome, and so are reports. If you find a bug, run into a limitation that matters for your work,
or would like a new feature, please [open an issue](https://github.com/Rodot-/elynx/issues). How to propose a
change, and the rules every change follows (tests, docs, results that don't change by accident), are in
{doc}`contributing`.

```{toctree}
:maxdepth: 2
:hidden:
:caption: User guide

quickstart
installation
data
configuration
cli
runs
dashboard
datasets
madeup_surveys
hosts
host_images
spectra
training_data
benchmarks
sharing
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Tutorials

tutorials/index
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Reference

surveys
classes
models/index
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

```{toctree}
:maxdepth: 1
:hidden:
:caption: Project

contributing
```
