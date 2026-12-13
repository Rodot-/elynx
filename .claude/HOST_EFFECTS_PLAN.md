# Host effects and distances (issue #31)

## Now
`VPEC` is 0 for every object; no weak lensing (`LENSDMU` not stored); host light adds no noise; no host
spectrum in the truth tables. ELAsTiCC used all three of the first: `GENSIGMA_VPEC: 300` km/s,
`WEAKLENS_PROBMAP_FILE: LENSING_PROBMAP_LogNormal+MICECATv1.DAT`, `HOSTLIB_MSKOPT: 2` (host noise).

## Data
`scripts/fetch_sndata_root.py` -> `$ELYNX_DATA_DIR/sndata_root/extracted/models/lensing/`:
`LENSING_PROBMAP_LogNormal+MICECATv1.DAT` (ELAsTiCC's; DES3YR; MICECATv1 for 0.4 < z < 1.4, log-normal above,
scaled below), `LENSING_PROBMAP_PLANCKCOSMO.DAT`, `STRONGLENS_P21.DAT`.

## Plan (each piece a run option, off by default, so existing run files give the same results)
1. **Peculiar velocities:** VPEC ~ N(0, sigma), sigma = 300 km/s (ELAsTiCC). The observed redshift is
   (1 + z_cos)(1 + VPEC/c) - 1; the light curve is redshifted with it, and the distance uses z_cos. Stored:
   `VPEC`, `SIM_VPEC`; reported redshifts include it.
2. **Weak lensing:** a magnification drawn from the probability map at the object's redshift; brightness shifted
   by `LENSDMU` (stored). Strongly lensed SNe Ia keep their own model.
3. **Host noise:** the host's light at the transient's position, inside each visit's PSF, adds Poisson noise
   (exponential disk with the host's size, offset and magnitude in the survey's band). Stored per point
   (`SIM_HOSTNOISE` or similar).
4. **Host spectrum:** see question 4.
5. Own random-number streams (nothing else in an object changes when a piece is turned on); docs, CHANGELOG,
   tests; a trial per class with and without.

## Decisions (Rodot-, PR #76, 2026-12-13)
1. VPEC sigma 300 km/s, on in TRAIN_04. 2. Lensing map: pros/cons posted (suggest PLANCKCOSMO default, MICECAT
option) - Rodot- 2026-12-13: "Let's go with your suggestion". 3. Host noise for all surveys. 4. Host SED: issue #78. 5. Order OK.

## Done
- Peculiar velocities: `peculiar_velocity: {sigma}`; `peculiar_velocities()` (own SeedSequence [batch seed,
  crc32("vpec")]), `observed_redshift_distance()` (Davis+11: d_L x (1+z_obs)/(1+z_cos)); HEAD `SIM_VPEC`
  (only when on); VPEC stays 0; augment `light_redshift()`. Trial (rubin+ztf, 100 SNIa-SALT3 + 100 TDE, seed 5):
  off == master (HEAD and PHOT DataFrame.equals); on: |dz| median 0.00103, add-survey PS1 verify max rel. error 0.
- Host noise: `host_noise: true` (training run file on). elynx/host_noise.py: exponential disk (catalogue r_e =
  SNSEP/DDLR), u..Ks mags (library + (HOSTGAL_MAG_r - hsc_r)) interpolated in log lambda at the band's mean
  wavelength, PSF area = psf_footprint (Roman N_Eff_Pix) x pixel_scale^2, electrons via ZEROPT; own rng
  detection_rng(*det_key, survey, "host"). Hosts drawn first when on (shifts other draws). PHOT
  SIM_HOSTGAL_PSFFLUXCAL. add-survey loads HostLibrary when cfg host_noise. Trial: off == earlier runs; LSST
  median host PSF flux 52 FLUXCAL, median err 7.99 -> 8.16; add-survey PS1 verify error 0.
- Weak lensing: elynx/lensing.py WeakLensing (SNANA map: inverse CDF per z, linear interpolation between z at the
  same u, z<zmin scaled by z/zmin, z>zmax last), own rng SeedSequence([seed, crc32("lens")]), drawn at z_cos;
  dist x 10^(0.2 dmu), distmod + dmu before class sampling; HEAD SIM_LENSDMU; SIM_DLMU unlensed; skipped for
  classes with lensing.enabled. Training run file: PLANCKCOSMO. Trial: off == earlier; true flux ratio =
  10^(-0.4 dmu) to 3e-7; add-survey verify 0; LENSDMU std 0.027 (z mix of SN Ia + TDE).
