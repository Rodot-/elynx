# Host images: colour gradients and a stamp per observation (issue #30)

## Now
- `elynx add-host-images` stores one F814W-shaped picture per host (HST, or GalSim's smooth fit). Every band is
  the same picture scaled to the band's brightness: no colour gradients.
- `HostImages.draw` gives reference images only (the host before the explosion), with one PSF per band from the
  survey card.

## Part 1: colour gradients
- GalSim's COSMOS catalogue has a bulge+disk fit for each HST galaxy (`bulgefit`, `use_bulgefit`): the bulge's
  share of the F814W light and the two shapes.
- `add-host-images` stores a second map per host: the bulge's share of the light in each stamp pixel (from the
  fit, drawn like the stamp). Galaxies without a usable fit (`use_bulgefit` false, ~5% plain-disk fallbacks) get
  no gradient (share 0 everywhere, as now).
- Colours: the bulge gets an old-star spectrum (the oldest of the host-spectrum templates), scaled so its F814W
  light is the fit's bulge share; the disk is the host spectrum minus the bulge (clipped at 0). Each band's image
  = stamp x (bulge share x bulge flux + (1 - share) x disk flux), so each band's total still equals the host's
  brightness in that band, as now.
- Option `gradients=True` in `draw`, `draw_surveys` and `HostImageLoader` (default off, so existing code gives the
  same images). Needs host spectra; without them, no gradient (and a warning).

## Part 2: a stamp per observation
- New `HostImages.draw_visits(rows, phot, ...)`: one image per PHOT row (one survey), using that visit's own
  PSF (`PSF_SIG1`), sky noise (`SKY_SIG`) and zero point (`ZEROPT`), plus the transient as a point source at the
  object's position with its noiseless flux (`SIM_FLUXCAL_TRUE`).
- Returns: the science image, the reference image (deeper, survey card PSF), their difference, and the noiseless
  versions as targets. The galaxy's and transient's own photon noise is added in the science image.
- On the fly in PyTorch, like the reference images (nothing new on disk); a `HostImageLoader` option adds the
  stamps of up to N visits per object to each batch.

## Datasets
- TRAIN_03_dev: rerun `add-host-images` (adds the bulge maps; the existing files and values are unchanged).
  TRAIN_03 is legacy and gets nothing new. TRAIN_04 run file: unchanged (host images are added after the run).

## Questions: see PR

## Decisions (Rodot-, PR #133, 2026-12-20)
1. Bulge = oldest host-spectrum template; disk = host spectrum minus bulge. 2. No gradient without a usable fit.
3. Per-visit noise: sky + photon noise of galaxy and transient. 4. On the fly AND a command writing per-visit
stamps to files for chosen objects. 5. TRAIN_03_dev rerun on babybunny, or on the main machine (allowed periods)
if it would take more than 3 hours.

## Done
