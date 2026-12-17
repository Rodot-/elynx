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
