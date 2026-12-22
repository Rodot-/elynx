# Host-galaxy images

Every object in a dataset has a host galaxy from the COSMOS2020 catalogue, with its brightness in u…Ks, its size and
the object's offset from its centre. `elynx add-host-images` adds a **picture** of each host, so a model can see the
galaxy the way a survey would before the explosion (a "reference image"). It changes no stored value: it only adds a
`HOSTIMG/` folder to the dataset.

The pictures are real Hubble Space Telescope (HST) images by default, with smooth models as an option. `elynx_data` then
draws them for any survey, on the fly: the right blur, pixel size, brightness in each band and sky noise, from the
survey's card. The same files work for the real surveys and every made-up survey.

## Quick start

```bash
# once: the GalSim COSMOS sample of HST galaxy images (6 GB, into data/galsim_cosmos)
galsim_download_cosmos -s 25.2 -d data/galsim_cosmos --nolink

# add host pictures to a dataset (TRAIN_03: 4 minutes with 14 jobs, 3.9 GB)
elynx add-host-images -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev --jobs 14
```

```python
from elynx_data.host_images import HostImages, HostImageLoader
from elynx_data.torch_data import make_loader

H = HostImages("$ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev").to("cuda")   # stamps on the GPU (2 GB for TRAIN_03) for speed
out = H.draw(H.rows(["390000002"]), "LSST")                     # one object, all 6 LSST bands
out["image"].shape                                              # (1, 6, 64, 64), nJy per pixel

loader = make_loader("output/exports/TRAIN_03_cards", "train", in_memory="cuda")
loader = HostImageLoader(loader, H, surveys=["LSST", "EUCLID"])
for batch in loader:
    batch["host_image"]["LSST"]            # (B, 6, 64, 64) reference images, with sky noise
    batch["host_image_noiseless"]["LSST"]  # the same without noise (a target)
    batch["has_host"]                      # (B,) objects without a host get empty images
```

## Where the pictures come from

GalSim's COSMOS sample (made for the GREAT3 challenge) holds about 88,000 HST galaxies (ACS F814W, brighter than 25.2
mag) with their PSFs and a smooth bulge+disk fit for each. It is a random subsample of the COSMOS galaxies, so only
about one host in three is in it, even among bright hosts (and almost none fainter than 25.2). So:

* **exact** (27% of TRAIN_03's hosts, 31% of its objects): the host itself is in the sample (within 0.3"): its own
  picture.
* **look-alike** (the rest): the HST galaxy closest to the host in i-band magnitude, size and redshift, stretched to
  the host's size. The match is close: median differences of 0.04 mag, 2% in size and 0.007 in redshift. Ground-based
  sizes in COSMOS2020 include the atmosphere's blur, so they are first converted to HST sizes (a fit on the exact
  matches; ground sizes are about twice the HST ones).

`hosts.parquet` says which (`MATCH`). A look-alike picture can be used by several hosts (TRAIN_03: 62,593 hosts, 32,085
different pictures).

**Smooth models** (`source="sersic"`): GalSim's bulge+disk fit of the same HST galaxy. Where that fit failed (5% of
TRAIN_03's hosts; a few fits have half-light radii of 10–170"), a plain disk of the right size and a random shape
(`SERSIC_FROM = size`).

**On the sky's frame.** GalSim's pictures come in the HST camera's own frame, not with north up. elynx mirrors them
and turns them by 260.2° (`HST_TO_SKY_TURN_DEG`), so a stored stamp has north up and east along the columns like the
real survey stamps. On 39 elongated exact matches in TRAIN_03_dev, the long axis of the HST picture now agrees with
the Legacy Surveys stamp to a median 0.4° (smooth models 0.7°); before, it was 40.5°, no better than random
([issue #167](https://github.com/Rodot-/elynx/issues/167)). Stamps made before this fix have `version: 1` in
`HOSTIMG.json`. Each object's picture is still turned to fit its offset (below), so this matters only when the picture
is compared with, or used next to, a real image of the same galaxy.

## Fitting the stored offset

The offset of each object from its host centre is already in the data (`HOSTGAL_RA/DEC` against `RA/DEC`) and is not
changed. A galaxy's angle on the sky is a free choice, so each picture is **turned** to the angle where the object's
offset lands on the most light. `FIT_HST` (and `FIT_SERSIC`) in `objects.parquet` give the light at the object relative
to the galaxy's brightest point, so you can see how well each object sits on its host (TRAIN_03 median: 0.11).
Turning the picture another 90° drops it to about 0.02.

## How a survey image is drawn

`HostImages.draw` (one survey) and `draw_surveys` (several at once) do, for each object and band:

1. **Blur** the stamp to the band's PSF and pixel size (Gaussian, in Fourier space; the blur already in the stamp
   is taken out). For ground surveys, stamp pixels are first summed in blocks of 2–8, which is much faster.
2. **Turn and resample** it onto the survey's pixels, centred on the object (default) or on the host
   (`centre="host"`). Row index grows to the north, column index to the east (`object_pixel` gives where the object
   is).
3. **Brightness:** the host's magnitude in the band. When the dataset has host spectra ({doc}`hosts`, `*_HOSTSED.parquet`),
   it is the object's host spectrum through the card's filter curve (photon-weighted mean f_nu). Otherwise it is
   read off the host's u…Ks magnitudes at the band's pivot wavelength (linear in log wavelength; flat beyond u and
   Ks), shifted to the object's redshift as for `HOSTGAL_MAG_*`. `band_flux=` (in `draw`, `draw_surveys` and
   `HostImageLoader`) picks: `"auto"` (default: the spectrum when there is one), `"spectrum"` or `"catalogue"`
   (the old way). Bands with more than 2% of their weight outside the spectra (1000 Å to 5 µm), and objects
   without a spectrum, use the magnitudes.
4. **Sky noise** of a reference image `extra_depth` deeper than one visit (default 1.25 mag): the noise per pixel
   that gives the card's 5-sigma depth for a point source.

Spectrum against magnitudes, on TRAIN_03_dev (all objects with a host; median difference / scatter, mag): LSST
and ZTF -0.05 to +0.02 / 0.06-0.14; Euclid and Roman -0.12 to -0.01 / 0.05-0.08; JWST F115W-F200W -0.11 to
-0.04 / 0.05-0.06. The spectra matter most where the magnitudes must be stretched: Swift UVW2, UVM2 and UVW1 come
out 0.77, 0.54 and 0.38 mag fainter (the old way held the u magnitude flat into the UV, while the spectra are
fitted to GALEX), and JWST F356W and F444W 0.28 and 0.44 mag fainter (the old way held Ks flat; the spectra are
fitted to Spitzer IRAC). Through the catalogue's own filters the spectra match `HOSTGAL_MAG_*` to -0.03 to +0.02
mag (u to y).

## Colour gradients

Real galaxies change shape with colour: the old, red stars sit in a central **bulge**, the young, blue ones in a
wider **disk**. So a galaxy looks more concentrated in red bands than in blue ones. With `gradients=True` (in
`draw`, `draw_surveys` and `HostImageLoader`; default off) each band is drawn in two parts:

* **Where the bulge is:** GalSim's bulge+disk fit of each HST galaxy gives the bulge's share of the light in every
  stamp pixel (`bulge_share.npy`).
* **How bright the bulge is in each band:** the bulge gets an old-star spectrum (EAZY's oldest, least dusty
  template), scaled so it gives the fit's share of the F814W light (`bulge_sed.npy`). The disk is the rest of the
  host's spectrum. Where the old spectrum is brighter than the whole host (blue hosts, in the infrared), the bulge
  takes all of that band's light.
* Each band is then bulge share × bulge picture + disk share × disk picture. **The band's total brightness doesn't
  change**; only the shape does.

```bash
elynx add-host-images -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev --bulge-only   # add to an existing HOSTIMG
```

A full `elynx add-host-images` writes these files too. The bulge spectra need host spectra (`elynx add-host-seds`
first); without them only the maps are written, and `gradients=True` stops with an error saying what to run.

```python
out = H.draw(rows, "EUCLID", gradients=True)
out["bulge_fraction"]          # (B, bands): the bulge's share of each band's light (0 without a bulge)
```

**Who gets a gradient:** only galaxies whose GalSim fit is a usable bulge+disk fit. GalSim uses a bulge+disk fit for
about 28% of its HST galaxies (a single Sérsic profile for the rest). We also drop fits whose bulge is larger than
the disk (10% of them; usually a fitting artifact) or whose sizes disagree with the measured size by more than 3×.
On TRAIN_03_dev that leaves 4,671 of 17,533 hosts (27%), or 8,187 of 28,554 objects (29%). The other objects get
the plain picture, unchanged.

**What it does** (TRAIN_03_dev, 500 objects with a bulge):

| | Bulge share (median) | Half-light radius ratio, red / blue band (median) |
|---|---|---|
| LSST g → y | 0.13 → 0.43 | 0.953 plain → 0.912 with gradients |
| Euclid VIS → H | 0.33 → 0.50 | 0.391 → 0.376 (in pixels; NISP pixels are 3× VIS's) |

Band totals stay the same (median difference 0.004%; the rest is light past the image edge). Time: 79 s and 1.6
GB with 2 CPU cores for TRAIN_03_dev; 600 MB of new files. Drawing is about 40% slower with gradients
(one RTX 2080, LSST: 4,900 objects per second without, 3,000 with).

## A picture at each observation

`HostImages.draw_visits` draws what one observation saw: the host plus the transient, with **that visit's own** blur
(`PSF_SIG1`), sky noise (`SKY_SIG`) and electrons per nJy (`ZEROPT`), from the PHOT table. For each visit it gives:

| Key | What it is |
|---|---|
| `science` | host (blurred with the visit's PSF) + transient (a point source with its noiseless flux, `SIM_FLUXCAL_TRUE`) + noise: the visit's sky noise and the photon noise of the galaxy and transient |
| `reference` | the host before the explosion, as `draw` gives it (the card's typical PSF, `extra_depth` deeper) |
| `difference` | science − reference |
| `*_noiseless`, `transient` | the same without noise, and the point source alone (targets) |
| `psf_fwhm`, `sky_sigma`, `has_host` | per visit |

Images are centred on the object. The difference is a plain subtraction (no PSF matching), so when the visit's blur
differs from the reference's, some host light is left over around the galaxy, as in a real difference image without
matching.

```python
from elynx_data.host_images import read_visits

v = read_visits(dataset, "LSST", classes=["SNIa-SALT3"], max_per_object=8)   # PHOT rows of one survey
out = H.draw_visits(v, "LSST", gradients=True, device="cuda")
out["difference"].shape                                                     # (len(v), 64, 64), nJy per pixel

loader = HostImageLoader(loader, H, surveys=["LSST"], visits=8)             # up to 8 visits per object
batch["visit_image"]["difference"]                                          # (B, 8, 64, 64); also visit_mask,
                                                                            # visit_mjd, visit_band
```

`max_per_object` (and the loader's `visits`) keeps the visit where the transient is brightest plus others at random,
chosen once. Speed on one RTX 2080: about 580 visits per second (each band is drawn separately, and both the
science and the reference image are drawn).

**Files for chosen objects:** `elynx visit-stamps` writes one FITS file per object, `<SNID>_<SURVEY>.fits`: image
cubes `SCIENCE`, `REFERENCE`, `DIFFERENCE` and their noiseless `*_TRUE` versions (one plane per visit, in time order)
and a `VISITS` table (MJD, band, PHOTFLAG, PSF FWHM, pixel size, sky noise, true flux).

```bash
elynx visit-stamps $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev -o stamps/ --survey LSST --class TDE \
    --max-objects 100 --visits 20 --gradients
```

Checks (`packages/elynx_data/tests/test_host_images.py` and the pilot): total light matches the host magnitude to
0.2% for all 7 surveys; galaxy centres land at the stored offsets (within 0.03"); the size is the galaxy's size plus
the survey blur, added in quadrature; the light at the object follows `FIT_HST` (rank correlation 0.98).

## In training

* **`HostImageLoader`** wraps any loader and adds `host_image`, `host_image_noiseless` and `has_host` for the chosen
  surveys (default: all with a card). The loader's order, epochs and `state_dict` are unchanged.
* **Augmentation** (`augment=True`, default): random 90° turns and mirror flips, the same for every survey of an object.
* **Splits:** a galaxy can host many objects (TRAIN_03: up to 288; up to 360 per look-alike picture), so a model could
  remember a galaxy and its class. Make the split by picture:

  ```python
  from elynx_data.splits import Split
  split = Split.make(catalog, method="host", host_images=H)    # no picture in two parts
  ```

  This replaces the default split by template; use it whenever you train on host images.
* **Speed** (TRAIN_03, an RTX 5070 Ti, stamps on the GPU): about 8,000 objects per second with LSST, Euclid and ZTF
  (13 bands of 64×64 pixels; 256 per batch, 2.8 GB of GPU memory), against about 230,000 per second without images.

## What a model can learn from the images alone

A tiny model that sees only LSST host images (no light curve) reaches a balanced accuracy of 0.205 on TRAIN_03's 12
broad classes (chance: 0.083; split by picture). The same tiny model on the host's catalogue numbers alone (u…Y
magnitudes and photo-z) reaches 0.206. So the images carry about the same class information as the host photometry
already in the dataset — through redshift and the host type each class prefers — and the object's position on its
host gives nothing away (offsets don't depend on the class in TRAIN_02/03; see {doc}`limitations`).

## Real survey images

All hosts are real COSMOS galaxies, so real surveys have pictures of the **same galaxies**. `elynx add-real-host-images`
cuts a stamp of each host from five surveys' own images: 64×64 for the four ground-based ones, 256×256 for JWST. A real stamp keeps that survey's true blur, noise,
depth, artefacts and neighbouring galaxies — things the drawn pictures above only model.

```bash
# once: download the tiles covering COSMOS (one file at a time, resumable)
python scripts/fetch_host_image_sources.py legacysurveys      # also panstarrs1, sdss, ztf, jwst

# cut stamps for every host (needs add-host-images first; TRAIN_03: 40 s to 7 min per survey)
elynx add-real-host-images -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev -s legacysurveys --jobs 12
```

```python
H.real_sources                                   # ['jwst', 'legacysurveys', 'panstarrs1', 'sdss', 'ztf']
out = H.draw_real(H.rows(["390000002"]), "legacysurveys")
out["image"].shape                               # (1, 4, 64, 64), nJy per pixel, real noise
out["bad"], out["noise_sigma"], out["object_pixel"]

loader = HostImageLoader(loader, H, surveys=[], real=["legacysurveys", "ztf"])   # real images only
batch["host_image_real"]["ztf"]                  # (B, 3, 64, 64); also host_bad_real, host_noise_real
```

TRAIN_03 (62,593 hosts):

| Survey | Bands | Pixel | Blur (median FWHM) | Hosts with a stamp | Size | Tiles |
|---|---|---|---|---|---|---|
| Legacy Surveys DR10 (DECam) | g r i z | 0.262" | 1.2–1.4" | all | 2.1 GB | 42 bricks, 3.8 GB |
| Pan-STARRS1 3π stacks | g r i z y | 0.25" | about 1.0–1.3" (typical values) | all | 2.5 GB | 16 skycells, 9 GB |
| SDSS DR17 (single visits) | u g r i z | 0.396" | about 1.2–1.5" (typical values) | all | 2.5 GB | 136 fields, 2.3 GB |
| ZTF reference images | g r i | 1.0" | 2.3–3.1" | 98% (i: 80%) | 1.5 GB | 30 images, 2.5 GB |

**JWST (COSMOS-Web).** The COSMOS-Web survey imaged 0.54 deg² of COSMOS with JWST's NIRCam, about a third of the
hosts. Its DR1 mosaics ({ref}`Franco et al. 2026 <ref-franco2026>`, {ref}`Casey et al. 2023 <ref-casey2023>`) have 0.06" pixels, 4 to 17 times finer than the
ground-based surveys', so the stamps are 256×256 (15" across) and show spiral arms, bars and faint neighbours. JWST
stamps were made for TRAIN_03_dev only: 5,936 of its 17,533 hosts (34%) have one, cut in 28 minutes with 8 jobs.

| Survey | Bands | Pixel | Blur (FWHM) | Hosts with a stamp | Size | Tiles |
|---|---|---|---|---|---|---|
| COSMOS-Web DR1 (JWST NIRCam, 60 mas) | F115W F150W F277W F444W | 0.06" | 0.04–0.15" (instrument values) | 34% (TRAIN_03_dev) | 9.8 GB (TRAIN_03_dev) | 20 tiles × 4 bands, 59 GB |

How the stamps are made:

* **Same layout as the other pictures:** column = east, row = north, the host in the middle (its exact sub-pixel place is
  stored). Legacy Surveys, Pan-STARRS1 and ZTF pixels already line up with north and east, so they are cut **without
  resampling**; SDSS frames are turned by about 90° and tilted 1.5°, and the COSMOS-Web mosaics by 20°, so they are
  resampled with a cubic spline (which smooths the noise a little).
* **Units:** nJy per pixel, from each survey's own published calibration (Pan-STARRS1: its asinh pixel scaling undone
  and the header zero point, as STScI documents; ZTF: `MAGZP`, and a smooth sky subtracted, because ZTF reference
  images keep their sky; JWST: MJy/sr times each pixel's solid angle, `PIXAR_SR`).
* **Noise and bad pixels:** noise per pixel from the survey's weight or uncertainty map (SDSS: measured from the stamp),
  and a mask of bad or missing pixels (also where a stamp runs off its tile).
* **The object:** placed at its stored offset, shrunk by `SCALE` (the host's size change to the object's redshift). The
  stamp is scaled by `10^(-0.4 DMAG)` so the host has the brightness the object's host should have. Its size isn't
  changed: 98% of objects are within 10% of the catalogue size (`scale_ok`).

**Calibration check.** For every tile and band, compact bright hosts are measured in a 6" aperture and compared with
the COSMOS2020 catalogue (HSC, or CFHT for u; for JWST, UltraVISTA J for F115W and H for F150W). The median offsets are
within ±0.15 mag (Legacy Surveys −0.10 to +0.02; Pan-STARRS1 +0.04 to +0.10; SDSS −0.03 to +0.15, noisy; ZTF −0.01 to
+0.10; JWST −0.02 to +0.07). No catalogue band is close to F277W or F444W, so those two aren't checked. This is the usual spread between surveys'
filters and the catalogue's own magnitudes, so no survey is corrected; each tile's offset is stored
(`TILE_ZP_OFFSET`) for anyone who wants to apply it.

**Limits of real stamps.** They show the host at the catalogue redshift (only its brightness is matched), carry real
neighbours that can overlap the host, and use one tile per host (where the stamp sits furthest inside). The PSF size
of Pan-STARRS1, SDSS and JWST is a typical value per band, not measured per tile; for JWST it's the instrument's
in-flight value, and the 60 mas mosaics are somewhat blurrier. JWST covers only the COSMOS-Web area, about a third of
the hosts.

## Limits

* **Colour gradients** only for the 27% of hosts with a usable bulge+disk fit, and only with host spectra; every other
  host has the F814W shape in every band. The bulge colour is one old-star template for every galaxy, and the bulge
  map comes from the smooth fit, laid over the real HST picture (so it follows the fit, not every clump).
* **Gaussian PSFs.** Reference images have no photon noise from the galaxy itself (per-visit science images do).
* **HST noise stays in the HST pictures** (very faint, about mag 27), also in the "noiseless" images.
* **Look-alikes** have the host's magnitude, size and redshift, but not its own shape.
* **Offsets in TRAIN_02/03 are wide:** they were drawn with ground-based galaxy sizes, which include the atmosphere's
  blur, so objects sit relatively far out on their galaxies (median light at the object: 11% of the peak).
* Only **TRAIN_03_dev** has host images so far (TRAIN_03 had them too, before it was deleted).

## Files

`<dataset>/HOSTIMG/`, described in its `README` and in {doc}`output_format`:

| File | What it holds |
|---|---|
| `hosts.parquet` | one row per host: library values, which HST picture, stamp pixel size and blur |
| `objects.parquet` | one row per object: host row, turn, size scale, magnitude shift, offset, fit |
| `stamps_hst.npy`, `stamps_sersic.npy` | float16, (hosts, 128, 128), maximum scaled to 1 |
| `HOSTIMG.json` | settings, counts and timing |
| `bulge_share.npy` | float16, (hosts, 128, 128): the bulge's share of the light per stamp pixel (0: no usable fit) |
| `bulge.parquet` | per host: `HAS_BULGE`, `BULGE_FRAC_F814W`, `BULGE_SUM_HST/SERSIC` |
| `bulge_sed.npy` | float32, (objects, wavelengths): each object's bulge spectrum, observed f_nu [µJy] (NaN: none) |
| `BULGE.json` | bulge settings, counts and the wavelengths of `bulge_sed.npy` |
| `real_<survey>.npy` | float16 (hosts, bands, 64, 64): real stamps, each band scaled to a peak of 1 (× `PEAK_NJY` = nJy) |
| `real_<survey>.mask.npy` | bad pixels, packed bits (`numpy.unpackbits`) |
| `real_<survey>.parquet` | one row per host and band: `HAS_IMAGE`, `PEAK_NJY`, `SIGMA_NJY`, `PSF_FWHM_ARCSEC`, `CENTRE_X/Y`, `TILE`, `APER6_FLUX_NJY`, `TILE_ZP_OFFSET` |
| `real_<survey>.json` | bands, wavelengths, pixel size, credit, counts and the calibration check |
