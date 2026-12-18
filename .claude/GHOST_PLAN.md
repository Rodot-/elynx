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

## Proposed method (pending answers on the PR)
1. Fit each GHOST host's PS1 grizy at its transient redshift with the same 13 templates used for our host
   spectra (`scripts/fit_host_seds.py`), giving rest-frame M_r and g−r. The COSMOS spectra give the same two
   numbers for our galaxies, so both catalogues are measured the same way.
2. Per class group, weight grid w(M_r, g−r) = (GHOST hosts) ÷ (all galaxies), smoothed, stored in `data/`.
3. New `host_model` option `grid: ghost_<class>` used instead of the formula weights.
4. Check: our hosts' M_r, g−r (and SN Ia masses) against GHOST's, per class.
