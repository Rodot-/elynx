# Host-galaxy images (issue #20) — plan

Status: **Steps 1-4 and 6 BUILT (2026-12-09), PR #21; step 5 (class placement for new datasets) not started.**
Results are in "Progress" at the end.

Original status: DECIDED (2026-12-09), building. Requested by the user on 2026-12-09
(issue #20): add host-galaxy images that follow from the host properties the dataset already
stores, and that are realistic for each transient class's host environment.

## What we have now (measured on TRAIN_03, 200,002 objects)

- Every object's host is a **real galaxy** from the COSMOS2020 Classic catalogue
  (`data/hosts/cosmos2020_hostlib.parquet`, 579,676 galaxies). The header stores its
  catalogue id (`HOSTGAL_OBJID`, or `SIM_HOST_OBJID` with safe columns), its library redshift
  (`HOSTGAL_ZTRUE_LIB`), mass, SFR, LSST-band magnitudes, and the transient's offset
  (`HOSTGAL_SNSEP` in arcsec, `HOSTGAL_DDLR`, and the host centre `HOSTGAL_RA/DEC`).
- TRAIN_03 uses **62,593 different galaxies**. One galaxy hosts up to 288 objects (low
  redshift, where COSMOS has few galaxies).
- The host is picked within a narrow redshift window, so its apparent size barely changes when
  moved to the transient's redshift: 90% of objects need a size change of under 10% (up to
  ~50% for KN_B19 at z ≈ 0.06). Real images can therefore be used almost as they are.
- 96% of objects have a host brighter than i = 25.2 (80% for SLSN-I, 83% for GRB afterglows).
- **Realism gaps found while investigating** (they matter as soon as images exist, because a
  model will see them):
  1. Every class has the same offset distribution: median `HOSTGAL_DDLR` ≈ 1.0 for all 40
     classes. Real TDEs sit at the nucleus, kilonovae are often far out (or hostless), long GRBs
     and SLSNe sit on the brightest regions, SNe Ia follow the old stars.
  2. The offset direction is random and ignores the galaxy's shape, so for an edge-on disk the
     transient can land well outside the visible light.
  3. No object is hostless; real kilonovae and some SLSNe/FBOTs have no detected host.
  4. SLSN-I, LGRB and FBOT hosts are ordinary star-forming galaxies (median log M ≈ 10). Real
     ones prefer faint, low-metallicity dwarfs (log M ≈ 8–9). TDEs prefer post-starburst (E+A)
     galaxies.

## Approach

### 1. Galaxy images from real HST data (recommended), with a model fallback

- **Source:** the COSMOS HST ACS F814W images (0.03"/pixel), through GalSim's ready-made
  COSMOS sample (`galsim.COSMOSCatalog`, F814W < 25.2, about 87,000 galaxies, ~4 GB download).
  Each stamp comes with its PSF, so GalSim can re-blur it correctly to any survey's PSF and
  pixel size. The same sample has bulge+disk (Sérsic) fits for every galaxy.
- **Match** our COSMOS2020 hosts to that sample by position (0.3"). Expected match rate:
  roughly 90%+ of objects (hosts brighter than 25.2 inside the ACS area). **Measured: 31% of objects (27% of
  hosts); the sample is a random subsample of COSMOS, see Progress.**
- **Fallback** for unmatched hosts (fainter or outside the ACS area): a smooth Sérsic model
  using the COSMOS2020 size (`flux_radius`), a mass-dependent profile shape, and a random axis
  ratio and angle. Flagged as `model` in a new column, so a user can drop them.
- **Colours:** the HST stamp gives the shape in one band. Each survey band is scaled to the
  host magnitude in that band (from COSMOS2020's u…Ks photometry, interpolated to the band's
  effective wavelength and shifted with the existing distance-modulus step). Version 1 has no
  colour gradients (bulge redder than disk); a later version could colour the bulge and disk
  parts of the Sérsic fit separately.
- **Redshift:** rescale the image size by the angular-diameter-distance ratio already used for
  `HOSTGAL_SNSEP` (≤10% for most objects), and its brightness by the existing distance
  modulus.
- **Why not ground-based (HSC) cutouts:** they are about as blurry as LSST and much blurrier
  than Euclid and Roman, so they can't be turned into space-telescope images; the HSC
  archive also needs an account.

### 2. Realistic placement of the transient (fixes gaps 1–4)

Placement is drawn from the galaxy image itself, per class (one setting in each class file,
like `host_weighting` today):

| Class family | Where the transient goes | Basis |
|---|---|---|
| SNe Ia, 91bg | follows the red (i-band) light, i.e. stellar mass | Anderson+2015 |
| SNe II, Ib, Ic, IIn | follows the light, weighted toward bright, blue regions | Anderson & James 2009; Kelly+2008 |
| Ic-BL, long GRB, SLSN-I | the brightest pixels (fractional light ≈ 1) | Fruchter+2006; Lunnan+2015 |
| TDE | the nucleus (offset < 0.1") | French+2020 |
| Kilonovae | the measured host-normalised offset distribution; some hostless | Fong+2022 |
| FBOT, LFBOT, ILOT, CART, PISN | star-forming light (best guess, labelled as such) | — |

Host choice changes too (gap 4): `host_weighting` gains options that prefer low-mass, high
specific-SFR hosts (SLSN, LGRB, FBOT) and post-starburst hosts for TDEs, plus a per-class
hostless fraction.

**These change stored values,** so they only apply to **new datasets** (for example a
TRAIN_04, or regenerating a class). TRAIN_01 stays frozen; TRAIN_02/03 are not rewritten.

**Existing datasets (TRAIN_02, TRAIN_03):** images are added without changing any stored
value. The stored offset is kept; the galaxy image is **rotated** (a free choice, since the
real galaxy's angle on the sky doesn't matter) to the angle where the stored offset falls on
the most light. A consistency number (the light at the transient's position relative to the
galaxy's peak) is stored, so users can see how well each one fits. TDEs and kilonovae in
these datasets keep their unrealistic offsets; the docs will say so.

### 3. What a user gets

- **Reference images:** a host-only image per object, per survey and band, as a deep
  pre-explosion coadd would show it: the survey card's PSF width, pixel size and depth (a
  reference image goes deeper than one visit; default: card depth + 1.25 mag, configurable).
  Default stamp 64×64 pixels (12.8" for LSST, 6.4" for Euclid VIS).
- **Noiseless versions** of the same images as a target (fits the existing target system,
  like noiseless light curves).
- Optional later: a **stamp at each observation** (reference + the transient's PSF at its
  position with its observed flux), for difference-imaging or alert-style models.
- In `elynx_data`: images become one more input/target type, with the same augmentations
  (flips, 90° turns) and the same survey splits; images are rendered on the fly on the GPU
  from stored HST stamps, so a new survey (including made-up ones) needs no new files.

### 4. Storage (fits the 250 GB budget on both machines)

| What | Size |
|---|---|
| GalSim COSMOS sample (download once, `data/`) | ~4 GB |
| One host stamp per used galaxy (62,593 for TRAIN_03, float32) | ~1–4 GB |
| Optional fixed export of reference images, TRAIN_03 × 7 real surveys | ~20 GB |

Rendering on the fly avoids storing per-survey images for 40+ made-up surveys.

### 5. Risks and checks

- **The same galaxy appears many times** (up to 288 objects). A model could memorise a host
  and its class. Mitigation: random flips/rotations, and a split option that keeps each host
  galaxy in only one of train/validation/test. A test checks that no host crosses the split.
- **Host-image shortcuts:** run the same "what can a model learn from this alone" check as for
  the light curves (tiny model on images only), and report it in `docs/limitations.md`.
- **Checks:** stamp flux matches the stored host magnitude (within the noise); image size
  matches `flux_radius`; for new datasets, the offset distribution per class matches the
  cited measurements; rotation trick: fraction of transients on visible light before/after;
  seeded reruns are identical; TRAIN_01 untouched.

### 6. Work and order (about 8–10 working days)

1. Download the GalSim COSMOS sample; match to our host library; report match rates. (1 day)
2. Image renderer from a survey card (PSF, pixels, depth), with tests on flux and size. (2 days)
3. `add-host-images` for existing datasets, with the rotation trick. Pilot on 2 classes,
   then TRAIN_03. (1–2 days)
4. `elynx_data` support: image inputs/targets, augmentations, host-aware split. (2 days)
5. Class-specific placement and host choice for new datasets. (2 days)
6. Docs (new page, tutorial notebook 6, limitations, roadmap), shortcut check. (1 day)

New package: `galsim` 2.8.5 from conda-forge. Dry run done: it adds only galsim, eigen, fftw,
future and lsstdesc.coord (about 9 MB), and changes nothing else.

## Questions for the user

1. **Images from HST data with a model fallback** (recommended), or smooth models only
   (simpler, no download, but no spiral arms or star-forming knots)?
2. **May I download the ~4 GB GalSim COSMOS sample** into `data/` on both machines?
3. **Which images:** reference images only first (recommended), or per-observation stamps
   with the transient in version 1 too?
4. **Realistic placement and host choice** (section 2) need new datasets. Make a TRAIN_04
   with them, and add images to TRAIN_03 with the rotation trick meanwhile? Or only add
   images to TRAIN_03 for now?
5. **Host-aware splits:** make "each host galaxy in only one split" the default when images
   are used?

## Decisions (Rodot-, PR #21 comment, 2026-12-09)

1. Hubble images are the default; smooth (Sérsic) models are also offered as an option, not only as fallback.
2. Download of the GalSim COSMOS sample approved. Also: an additional 250 GB on the NVMe drive for future
   development (500 GB in total there).
3. Start with reference images.
4. Only add images to TRAIN_03 for now (no TRAIN_04; class-specific placement stays planned, not built).
5. Yes: each host galaxy in only one split is the default when images are used.


## Progress (2026-12-09)

- **Match (step 1):** the GalSim 25.2 sample is a random ("fair") subsample, so only 27% of TRAIN_03's 62,593
  hosts (31% of objects) are in it, even 34% of hosts brighter than i=22 (93% of hosts lie inside its area).
  Decision (mine, within "Hubble images are the default"): every other host gets an **HST look-alike** — the
  sample galaxy nearest in (i mag / 0.25, log HST size / 0.05, z / 0.05). Ground FLUX_RADIUS is ~2x the HST one;
  a quadratic fit on exact matches converts it first. Look-alike medians: 0.04 mag, 2% size, 0.007 z;
  32,085 distinct pictures for 62,593 hosts. `MATCH` column says which. Sersic fits that disagree with
  FLUX_RADIUS by >3x (failed fits, hlr 10-170") are replaced by a plain disk (`SERSIC_FROM=size`, 5%); they
  also caused 216 GB FFT requests (OOM) in the first TRAIN_03 run.
- **Stamps:** 128x128 float16 per host, pixel = FLUX_RADIUS*16/128 clipped to 0.03-0.2", PSF max(0.12",
  2.5 px). Per object: SCALE (D_A ratio), DMAG, offsets, ANGLE_DEG, FIT_*.
- **Rotation trick:** TRAIN_03 median light at the object 0.11 of peak (HST), 0.05 (smooth); 90 degrees
  off: 0.02. Rendered images agree with FIT_HST (Spearman 0.98 on the pilot).
- **Renderer (step 2):** `elynx_data.host_images`; flux within 0.2% of the host magnitude for all 7 surveys,
  centroids within 0.03", size = quadrature sum. Speed 8k objects/s for LSST+Euclid+ZTF (13 bands, 64 px) on the
  RTX 5070 Ti with stamps on the GPU; block-summing stamps limited to sigma/8 and pixel/4 (larger blocks lost
  0.4% of the light).
- **TRAIN_03 (step 3):** 4 min with 14 jobs, 3.9 GB, on the main machine; copied to babybunny (checksums
  match). A_DATASET.json `host_images` entry and A_HISTORY line added.
- **elynx_data (step 4):** HostImageLoader (turns/flips), Split host+host_images (by picture; 0 pictures in two
  parts on TRAIN_03).
- **Shortcut check (step 6):** images-only tiny CNN (LSST, 32 px) 0.205 balanced accuracy on 12 broad classes vs
  host catalogue numbers only (u..Y + photo-z) 0.206; chance 0.083. Images add no class information beyond the
  host photometry.
- **New finding:** TRAIN_01-03 offsets used ground-based sizes (seeing-inflated), so offsets are ~2x too wide
  relative to real galaxies. Documented in limitations; fix belongs with step 5 (new datasets).

## New requests (Rodot-, PR #21 comments, 2026-12-09 23:43-23:44 UTC)

1. "do not limit the image sources to Hubble. Try to also build images from real ZTF, JWST, PanSTARRS, etc. galaxy
   images if they are available and easy to access without overloading host servers. Some of these can be found
   with blast from scimma using their APIs."
2. "Make sure to also pull the latest changes in the remote so that there are no merge conflicts" (done: master
   merged into the branch, aa10ccd).
3. "Look at SDSS and Galaxy Zoo for host galaxy images as well"

Note: these arrived before the PR was marked ready (19:05 CST); it was marked ready without re-reading them, then
returned to draft.

### Plan (proposed in PR #21, waiting for answers)

All our hosts are real COSMOS galaxies in one ~2 deg^2 patch (RA ~150, Dec ~+2.2), so **real images of the same
galaxies** exist in many surveys. A "real" image source = cut a stamp of the actual host from that survey's own
coadd, so it has that survey's true PSF, noise, depth and neighbours. Small corrections for the object's redshift
(DMAG; size change <10% for most objects) are applied to the flux only (no resampling of real noise).

Fetch strategy (no per-object requests): download the few big coadd tiles covering COSMOS once, then cut 62,593
stamps locally.

| Source | Bands | Covers | How | Rough size |
|---|---|---|---|---|
| Legacy Surveys DR10 (DECam) | g r i z (+ WISE) | all | brick coadds (~70 bricks), static files | ~20 GB |
| Pan-STARRS1 3pi stacks | g r i z y | all | MAST skycells (~20) | ~10 GB |
| SDSS DR17 | u g r i z | all | SAS frames | ~1 GB |
| ZTF reference images | g r i | all | IRSA reference images (a few field/CCD quadrants) | ~2 GB |
| JWST COSMOS-Web DR1 | F115W F150W F277W F444W | 0.54 deg^2 (~1/4 of hosts) | 20 mosaic tiles, 60 mas | ~50+ GB (to check) |
| HSC-SSP (optional) | g r i z y | all, deep | needs a free account | ~20 GB |

Stamps: 64x64 per band per host (float16), about 10 GB for 20 bands. Stored as `HOSTIMG/real_<survey>.npy` plus a
mask of missing stamps.

Galaxy Zoo: Galaxy Zoo: Hubble classified COSMOS galaxies (and GZ DESI the Legacy Surveys ones). Its images are
the same HST/Legacy cut-outs, so use it for **morphology labels** (a possible target, and a check that look-alikes
match the host's type), not as a separate image source.

Blast (blast.scimma.org): finds hosts of real TNS transients and stores their survey cut-outs (PS1, SDSS, DES,
2MASS, WISE, GALEX...). It can't fetch images of our simulated positions without one request per object, so use it
only for a **check**: compare our survey images with Blast's real host images of real transients of the same
classes (a few hundred API calls, rate-limited).

### Decisions (Rodot-, PR #21 comment, 2026-12-10 01:10 UTC)

1. Order: yes. Legacy Surveys, Pan-STARRS1 and SDSS first, then ZTF, then JWST.
2. JWST: on the NVMe drive only (raw mosaics and JWST stamps; not copied to babybunny).
3. HSC: not right now.
4. Galaxy Zoo and Blast: neither, shelved for now.

### Progress on real survey images (2026-12-09 evening, main machine)

- Downloads on the NVMe drive (folder in ELYNX_HOST_IMAGE_SOURCES, set in ./env): Legacy Surveys
  DR10 42 bricks (546 files, 3.8 GB), PS1 16 skycells x 5 bands (240 files, 9 GB), SDSS 136 fields x 5 (680 files,
  2.3 GB; SkyServer was down, used window_flist.fits), ZTF 30 reference images (60 files, 2.5 GB). One file at a time,
  1 s pause. Repeatable with scripts/fetch_host_image_sources.py.
- `elynx add-real-host-images` (src/elynx/real_host_images.py): 64x64 stamps, column=east/row=north, no resampling for
  LS/PS1/ZTF (aligned), cubic spline for SDSS (90 deg + 1.5 deg tilt; spline prefilter once per tile). Orientation
  checked with neighbouring hosts (98-99% on the expected side). TRAIN_03: LS 40 s, PS1 91 s, SDSS 393 s, ZTF 286 s
  (12 jobs); 8.3 GB.
- Calibration: each survey's own (PS1 asinh undone, verified equal to STScI linear cutouts; header ZP with EXPTIME;
  the per-pixel exp map was tried and does not explain offsets, slope 0.07). 6" aperture on compact hosts vs
  COSMOS2020 (median flux ratio): LS -0.10..+0.02, PS1 +0.04..+0.10, SDSS -0.03..+0.15, ZTF -0.01..+0.10. Not
  corrected; TILE_ZP_OFFSET stored.
- ZTF reference images keep their sky: subtracted a 128-px box background. ZTF i covers 80% of hosts.
- JWST: cosmos2025.iap.fr (COSMOS-Web DR1 portal) timed out twice; retry later.
- Real stamps copied to babybunny's TRAIN_03 (checksums match); JWST stays NVMe only (user decision).
- JWST source: only the official portal cosmos2025.iap.fr has the DR1 i2d tiles (20 tiles, 30/60 mas, SCI/ERR/WHT);
  it timed out again at 22:40 CST. CDS has only HiPS (resampled) maps; not used. Retry in the GitHub checks.
  Cite Franco et al. 2025 (arXiv:2506.03256), Shuntov et al. 2025 (arXiv:2506.03243); acknowledge CANDIDE.
- 2026-12-10: the portal was still down at 08:23 CST (all retries since 22:40). User decision: mark PR #21 ready
  without JWST; JWST is a follow-up PR, tracked in issue #25. After #21 is merged: open issues for all planned
  future features.

## JWST / COSMOS-Web (issue #25, branch jwst-host-images, 2026-12-22)
- Downloaded 2026-12-21/22: 160 files (60 mas sci+err, A1-A10/B1-B10, F115W F150W F277W F444W), 59 GB, NVMe
  `HostImageSources/cosmosweb_dr1` (portal https://cosmos2025.iap.fr/data/nircam/extensions/...). `done/` holds markers.
- Mosaics: 9600x12455 float32, MJy/sr, PIXAR_SR 8.4616e-14 (84.6 nJy per pixel per MJy/sr), rotated 20 deg (resampled),
  no-data = exactly 0 in sci and err (no NaN). One band read: 10 s, 1.9 GB; a worker peaks at 3.1 GB.
- Source `jwst`: 256 px at 0.06" (as decided in PR #21); pivots from elynx's JWST card; typical PSF = JDox in-flight
  FWHM (0.040/0.050/0.092/0.145"), the mosaics are broader. Calibration check: F115W vs UltraVISTA J, F150W vs H.
- Test on tile A1 (413 hosts, scratch copy): 401 with stamps, offsets +0.08 (F115W-J), -0.03 (F150W-H); position
  angles match Legacy Surveys (median 0.8 deg). HST stamps don't match either (median 40-50 deg at any rotation):
  pre-existing, raised in the PR.
- Credits: Casey 2023 ApJ 954 31; Franco 2026 ApJ 999 200; Shuntov 2025 A&A 704 A339; portal hosted on CANDIDE (no
  acknowledgement text requested on the portal).
