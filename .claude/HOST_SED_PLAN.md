# Plan: host spectra (SEDs) in the truth tables (issue #78)

User decision (#78, 2026-12-13): option 1 (more COSMOS2020 columns), with option 2 (fit only the magnitudes
already stored) as an option.

## What the catalogue has (IRSA `cosmos2020c`, checked 2026-12-17)
- Photometry in 37 bands: CFHT u, u*; HSC grizy; Suprime-Cam B, g+, V, r+, i+, z+, z++ and 12 intermediate + 2
  narrow bands; UltraVISTA YJHKs + NB118; IRAC ch1, ch2; GALEX FUV, NUV (2" aperture fluxes, plus totals).
- LePhare best fit: `lp_model` (BC03 template number), `lp_age`, `lp_dust` (E(B-V)), `lp_attenuation` (dust law),
  at `lp_zpdf`; absolute magnitudes FUV..Ks.
- EAZY: photo-z, mass, SFR, rest-frame U/B/V/J, line luminosities; not the template coefficients.

## Proposal
1. `scripts/fetch_cosmos2020_photometry.py`: the 37 bands' fluxes and errors for the host library's galaxies
   (same cuts and RA stripes as the other COSMOS2020 scripts, one request at a time, cached), to
   `$ELYNX_DATA_DIR/hosts/cosmos2020_photometry.parquet`. Filter curves from SVO, templates from EAZY's
   repository (13 FSPS templates, `corr_sfhz_13`, the set used for COSMOS2020's EAZY fits).
2. `scripts/fit_host_seds.py`: per galaxy, a non-negative fit of the 13 templates at the catalogue redshift to
   its photometry (aperture fluxes scaled to total). Output: 13 coefficients per galaxy, fit chi2 and bands
   used, in `cosmos2020_seds.parquet`. Option 2: the same fit with only the stored 10 magnitudes.
3. elynx: `elynx.hostsed.host_sed(coeffs, wave, z)` gives the observed or rest-frame spectrum; the HEAD/truth
   tables get the 13 coefficients (`SIM_HOSTSED_C00..C12`) and the template-set name in A_DATASET.json, so the
   spectrum can be rebuilt anywhere without storing it (13 floats per object). Optional: a spectra file on a
   wavelength grid.
4. Checks: synthetic magnitudes from the fitted SEDs against the catalogue (bands used and the stored ones);
   residual scatter per band; comparison with LePhare's rest-frame colours.
5. Docs (hosts page, output columns), CHANGELOG, tests.

## Decisions (Rodot-, PR #114, 2026-12-17)
1. (a) EAZY templates; LePhare BC03 rebuild later: #115. 2. Store the spectrum as well as the weights.
3. Truth tables only; host stamps / host noise from the spectra: #116. 4. Add to TRAIN_03_dev and the TRAIN_04 run file.

## Done (2026-12-17)
- Photometry: 579,676 of 579,676 host-library galaxies, 37 bands, 59 MB (`cosmos2020_photometry.parquet`).
- Fit: 579,673 fitted (3 have < 3 bands), median 35 bands, 25 s. Residuals at S/N > 10: scatter 0.05-0.07 mag
  (IRAC 0.09), offsets up to 0.16 (IA679); HSC bands 0.05-0.08 brighter than the fit. Against mag_auto (486
  random galaxies, i < 24): offsets -0.05..+0.07, scatter 0.05-0.10. Stored-10 option: spectra differ from the
  37-band ones by 0.17 mag NMAD (rest UV/optical), 0.48 mag at 1.6 um.
- Zero-point iterations tried: they drift slowly between passes (HSC +0.05 -> +0.11 over 3 passes, median-zero
  normalization; worse when anchored to HSC i), so off by default (`--zp-iterations`). Asked on PR #114.
- #117 (user: "Apply the corrections"), PR #118: the drift is the smooth part (templates follow any smooth
  change). Taking out a line still drifted (curvature: IRAC -0.33 after 30 passes); taking out a cubic in log
  wavelength settles in 5 passes (degree 5 gives the same). HSC-anchored. All hosts: HSC mean offset
  0.066 -> 0.016, all bands mean |offset| 0.040 -> 0.013, scatter unchanged. TRAIN_03_dev (|z - z_lib| < 0.01,
  9,649 objects): LSST r/i minus HOSTGAL_MAG +0.044/+0.077 -> -0.028/+0.009. Old fit kept as
  `cosmos2020_seds_nozp.parquet` on the NVMe drive. The `_stored` fit was not redone (still uncorrected).
- Objects: weights scaled from z_lib to SIM_REDSHIFT_CMB by (D_lib/D)^2 (1+z)/(1+z_lib); templates taken at z_lib.
  Spectra: 250 log-spaced wavelengths 1000 A - 5 um, observed f_nu uJy, float32, Madau IGM.
- `hosts.sed: true` (training.yaml) and `elynx add-host-seds` give identical values; sed on/off changes no other value.
- TRAIN_03_dev (NVMe and babybunny): all 28,554 objects, +50 MB; HEAD/PHOT/TRUEGRID hashes match the untouched copy.
