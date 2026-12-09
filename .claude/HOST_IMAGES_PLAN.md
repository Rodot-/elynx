# Host-galaxy images (issue #20) — plan

Status: **DECIDED (2026-12-09), building.** Requested by the user on 2026-12-09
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
  roughly 90%+ of objects (hosts brighter than 25.2 inside the ACS area).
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
