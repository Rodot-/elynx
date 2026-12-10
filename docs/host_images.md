# Host-galaxy images

Every object in a dataset has a host galaxy from the COSMOS2020 catalogue, with its brightness in u…Ks, its size and
the object's offset from its centre. `elynx add-host-images` adds a **picture** of each host, so a model can see the
galaxy the way a survey would before the explosion (a "reference image"). It changes no stored value: it only adds a
`HOSTIMG/` folder to the dataset.

The pictures are real Hubble Space Telescope (HST) images by default, with smooth models as an option. `elynx_data` then
draws them for any survey, on the fly: the right blur, pixel size, brightness in each band and sky noise, from the
survey's card. The same files work for the 7 real surveys and every made-up survey.

## Quick start

```bash
# once: the GalSim COSMOS sample of HST galaxy images (6 GB, into data/galsim_cosmos)
galsim_download_cosmos -s 25.2 -d data/galsim_cosmos --nolink

# add host pictures to a dataset (TRAIN_03: 4 minutes with 14 jobs, 3.9 GB)
elynx add-host-images -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03 --jobs 14
```

```python
from elynx_data.host_images import HostImages, HostImageLoader
from elynx_data.torch_data import make_loader

H = HostImages("$ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03").to("cuda")   # stamps on the GPU (2 GB) for speed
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
3. **Brightness:** the host's magnitude in the band, read off its u…Ks magnitudes at the band's pivot wavelength
   (linear in log wavelength; flat beyond u and Ks), shifted to the object's redshift as for `HOSTGAL_MAG_*`.
4. **Sky noise** of a reference image `extra_depth` deeper than one visit (default 1.25 mag): the noise per pixel
   that gives the card's 5-sigma depth for a point source.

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

## Limits

* **One picture per galaxy:** every band has the F814W shape (no colour gradients: bulges aren't redder than disks).
* **Gaussian PSFs**, and no photon noise from the galaxy itself.
* **HST noise stays in the HST pictures** (very faint, about mag 27), also in the "noiseless" images.
* **Look-alikes** have the host's magnitude, size and redshift, but not its own shape.
* **Offsets in TRAIN_02/03 are wide:** they were drawn with ground-based galaxy sizes, which include the atmosphere's
  blur, so objects sit relatively far out on their galaxies (median light at the object: 11% of the peak).
* Only **TRAIN_03** has host images so far.

## Files

`<dataset>/HOSTIMG/`, described in its `README` and in {doc}`output_format`:

| File | What it holds |
|---|---|
| `hosts.parquet` | one row per host: library values, which HST picture, stamp pixel size and blur |
| `objects.parquet` | one row per object: host row, turn, size scale, magnitude shift, offset, fit |
| `stamps_hst.npy`, `stamps_sersic.npy` | float16, (hosts, 128, 128), maximum scaled to 1 |
| `HOSTIMG.json` | settings, counts and timing |
