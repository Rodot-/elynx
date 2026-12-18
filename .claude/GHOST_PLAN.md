# Hosts matched to GHOST (#67)

GHOST (Gagliano et al. 2021): 16,228 transients with Pan-STARRS1 host photometry. Public table `GHOST.csv`
(82 MB, the file the `astro_ghost` package downloads), stored at `$ELYNX_DATA_DIR/ghost/GHOST.csv`.

## What GHOST has (checked 2026-12-18)
| Class group | Hosts | With transient redshift | With host stellar mass |
|---|---|---|---|
| SN Ia | 10,127 | 7,369 (median z 0.083) | 1,429 |
| SN II (II, IIP, IIn, IIb) | 4,840 | 2,190 (median z 0.040) | 0 |
| SN Ib/c | 865 | 450 (median z 0.040) | 0 |

- Host photometry: PS1 grizy Kron magnitudes (median r = 17.9, 95% brighter than 21.8), colours, DLR offsets.
- Masses exist only for some SN Ia hosts, so a mass–sSFR match can't cover SN II or Ib/c.

## What COSMOS2020 has at GHOST's redshifts
| z | Galaxies | log M > 9 | log M > 10 |
|---|---|---|---|
| 0–0.1 | 3,203 | 36 | 0 |
| 0.1–0.2 | 12,514 | 565 | 89 |
| 0.2–0.4 | 49,420 | 6,210 | 1,989 |

COSMOS covers 2 deg², so it has almost no massive galaxies at z < 0.1, where most GHOST hosts are. A weight
that compares GHOST hosts to COSMOS galaxies at the same redshift can't be built. The weight has to be a
function of the galaxy's own rest-frame properties, applied at any redshift (like today's formula weights).

## Method (agreed on PR #120)
1. Fit each GHOST host's PS1 grizy at its transient redshift with the same 13 templates used for our host
   spectra (`scripts/fit_host_seds.py`), giving rest-frame M_r and g−r. The COSMOS spectra give the same two
   numbers for our galaxies, so both catalogues are measured the same way.
2. Per class group, weight grid w(M_r, g−r) = (GHOST hosts) ÷ (all galaxies), smoothed, stored in `data/`.
3. New `host_model` option `grid: ghost_<class>` used instead of the formula weights.
4. Check: our hosts' M_r, g−r (and SN Ia masses) against GHOST's, per class.

## Results (2026-12-18)
- NSA v1.0.1 downloaded (2.5 GB); 372,206 galaxies at 0.005 < z < 0.1, r < 17.77, used with 1/Vmax.
- Grids: 4,024 SN Ia, 1,508 SN II, 359 SN Ib/c hosts. NSA weighted by the grid matches GHOST's M_r
  quantiles within 0.15 mag and g − r within 0.08 (SN II, Ib/c red tails trimmed by smoothing).
- COSMOS draws: right brightness at z 0.3–0.6 (SN Ia median M_r −20.2 vs −20.3), bluer at high z
  (evolution), dwarfs only at z < 0.1 (COSMOS volume; separate step).
- Mass check vs NSA: GHOST SN Ia hosts 0.1–0.2 mag fainter below log M 10.5, 0.3–0.9 above (PS1 Kron
  likely misses light in big galaxies). Against COSMOS the gap was 0.5 mag, mostly evolution.
- Details in docs/hosts.md, "Matching GHOST".

## Added on PR #120 (Rodot-: "Let's do all of it")
- COSMOS2020 above z = 4.6: 11,505 galaxies (i < 27 or y < 27) in cosmos2020_hostlib_highz.parquet,
  appended after the sorted main file, so seeded draws below z 4.3 are identical (checked).
- NSA nearby hosts (`hosts: {nearby: nsa}`): 555,424 galaxies in 8,584 deg^2; bright-from-NSA /
  faint-from-COSMOS partition at r = 17.77, per-area weights. Mass/SFR from 50 nearest COSMOS
  neighbours in (g-r, r-i, i-z, M_r); NSA u band dropped (0.3 mag too blue in u-g); B300 SFRs unusable.
- GHOST grids: faint rows (M_r > -15.25) follow light; without it COSMOS dwarfs dominated.
- With both: drawn SN Ia hosts at z 0.005-0.1 match GHOST within 0.1 mag (M_r median) and 0.03 (g-r).
- Open: step at z = 0.12-0.2 (COSMOS still short of massive galaxies); NSA hosts have no real images.
