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
