# Host galaxies by class

Every simulated object gets a real galaxy from COSMOS2020 as its host (or, with `hosts.nearby: nsa`, a
nearby galaxy from the NASA-Sloan Atlas; see [Nearby and distant galaxies](#nearby-and-distant-galaxies)), at
its real sky position (see {doc}`simulation`). By default, all classes pick hosts with one of three simple rules (stellar mass, star
formation, or the Sullivan et al. 2006 mix for SNe Ia) and sit in them the same way. With
`hosts.class_models: true` in a run file, each class instead uses its own **host model**, following SCOTCH
({ref}`Lokken et al. 2023 <ref-lokken2023>`):

- **which galaxy** hosts it (its mass, star formation and metallicity);
- **where in the galaxy** it sits, and whether it is too far out to be matched to its host;
- **how the transient depends on its host** (SN Ia stretch and brightness, dust).

The training run file (`configs/runs/training.yaml`, used for ELYNX_FULL_01) turns this on. TRAIN_01–03 were
made without it, and existing run files still give exactly the same results.

## Turning it on

```yaml
hosts: {class_models: true}
```

Each class file has a `host_model` section, which is used only when this is on.

## Which galaxy

The candidates are the galaxies within ±0.02(1 + z) of the object's redshift, as before. Each candidate's
weight is the product of these optional pieces:

| Key | What it does |
|---|---|
| `base` | the starting weight: `mass`, `sfr`, `mass+sfr` (Sullivan et al. 2006) or `uniform` |
| `mass_power: p` | multiply by (stellar mass)^p |
| `ssfr_cut: x` | no hosts with log sSFR below x (sSFR = SFR / mass, per year) |
| `ssfr_taper: {threshold, side}` | fade out hosts below (`side: below`) or above (`side: above`) the threshold, as exp(−distance in log sSFR) |
| `ssfr_peak: {center, width}` | a Gaussian in log sSFR, to favour galaxies near `center` (TDEs: the green valley) |
| `psb_boost: {factor}` | multiply the weight of post-starburst galaxies by `factor` (needs `scripts/fetch_cosmos2020_restframe.py`; see below) |
| `metallicity: {center, width}` | a Gaussian in gas metallicity 12 + log(O/H) |
| `preset: slsn` or `tde` | SCOTCH's formulas for superluminous supernovae and tidal disruption events |
| `x1_mass: true` | SNe Ia with negative stretch (x1 < 0) avoid hosts below 10^10 solar masses, by exp(−x1²) |
| `grid: ghost_snia`, `ghost_snii` or `ghost_snibc` | multiply by how much more often a galaxy of that brightness and colour hosts the class in the GHOST catalogue (use with `base: uniform`; see [Matching GHOST](#matching-ghost)) |

Metallicity isn't in COSMOS2020, so it comes from each galaxy's mass and star formation with the
fundamental metallicity relation of {ref}`Mannucci et al. 2010 <ref-mannucci2010>`, with the low-mass form
of {ref}`Mannucci et al. 2011 <ref-mannucci2011>` below log M − 0.32 log SFR = 9.5 (their Eq. 2 combines
the two).

### What each class uses

| Classes | Host model | Source |
|---|---|---|
| SN Ia (SALT2, SALT3, lensed) | Sullivan mix, stretch–mass link, mass step | SCOTCH Sec. 6.1, Vincenzi et al. 2021 |
| SN Ia (BayeSN, Hsiao, 91T) | Sullivan mix | SCOTCH Sec. 6.1 |
| SN Iax | Sullivan mix, fading below log sSFR = −11.5 | SCOTCH Eq. 3 |
| SN 1991bg-like | Sullivan mix, fading above log sSFR = −11.5 | SCOTCH Eq. 4 |
| SN II, IIb, IIn, IIP, IIL | SFR × mass^0.16, none below log sSFR = −11.5 | SCOTCH Eq. 5, on an SFR base |
| SN Ib, Ibn, Icn, Ib/c | SFR × mass^0.36, none below log sSFR = −11.5 | SCOTCH Eq. 6, on an SFR base |
| SN Ic | as Ib, and metallicity near 8.9 (width 0.11) | SCOTCH Eq. 7–8 |
| SN Ic-BL, long-GRB afterglows | as Ib, and metallicity near 8.5 (width 0.1) | SCOTCH Eq. 7–8 |
| SLSN-I, PISN | SCOTCH's SLSN formula | SCOTCH Eq. 9 |
| FBOT, LFBOT | SCOTCH's SLSN formula (star-forming dwarfs) | stand-in |
| TDE | stellar mass × a Gaussian in log sSFR around −11.0 (width 0.5), central placement | green valley: Hammerstein et al. 2021, Law-Smith et al. 2017; see below |
| Kilonovae | stellar mass | as before |
| CART, ILOT | as before | |

Where SCOTCH used a fit to observed hosts (a smooth fit to DES SN Ia hosts, and short-GRB hosts for
kilonovae), elynx uses the simpler rule in the table; those observed samples aren't public in a form
elynx can use.

**Changes from SCOTCH, measured on COSMOS2020.** SCOTCH applied its weights to galaxy libraries already
matched to observed supernova hosts; elynx applies them to the whole COSMOS2020 catalogue, which is mostly
dwarf galaxies. Used as published, they give hosts that are too small:
- **Core-collapse supernovae:** with the mass powers alone, SN II hosts had a median log stellar mass of 8.1
  in a 100-object trial (9.7 before). elynx keeps star formation as the starting weight (core-collapse rates
  follow star formation) and multiplies SCOTCH's mass power and cut on top: median log mass 9.9 (SN II) and
  10.1 (SN Ib/c) for galaxies at z = 0.1–0.5.
- **TDEs:** SCOTCH's formula, exp(−log SFR), picked galaxies with almost no star formation, which COSMOS2020
  lists in large numbers: median log mass 8.8, 72% passive. Real TDE hosts are mostly around 10^10 solar
  masses, between star-forming and passive ({ref}`French et al. 2020 <ref-french2020>`). elynx keeps stellar-mass weighting for TDEs
  and their central placement, and multiplies by a Gaussian in log sSFR centred on −11.0 (width 0.5), because
  TDE hosts are mostly "green valley" galaxies ({ref}`Hammerstein et al. 2021 <ref-hammerstein2021>`,
  {ref}`Law-Smith et al. 2017 <ref-lawsmith2017>`). The formula is still available as `preset: tde`.

  **Why −11.0 and 0.5:** the green valley lies roughly between log sSFR −11.5 (elynx's line between passive
  and active galaxies) and −10.5 (star-forming galaxies). The peak sits in its middle, and one width reaches
  both edges. These are reasonable round numbers, not a fit; issue #89 collects such choices for the model
  pages.

  The weights alone, on the 111,526 COSMOS2020 galaxies at 0.05 < z < 0.6 (fractions of host weight by log sSFR):

  | TDE host weights | Median log M* | Median log sSFR | below −11.5 | −11.5 to −10.5 | above −10.5 |
  |---|---|---|---|---|---|
  | mass only (before) | 10.73 | −11.04 | 38% | 25% | 37% |
  | mass × peak at −11.0, width 0.5 (now) | 10.85 | −11.05 | 19% | 68% | 13% |

  **Post-starburst hosts** (option `psb_boost`, off for TDEs). Many TDE hosts are post-starburst ("E+A")
  galaxies: over-represented 33–190 times in SDSS ({ref}`French et al. 2016 <ref-french2016>`) and about 22
  times in ZTF ({ref}`Hammerstein et al. 2021 <ref-hammerstein2021>`). elynx can flag such galaxies from
  their rest-frame colours with the UVJ selection of {ref}`Whitaker et al. (2012) <ref-whitaker2012>`
  (quiescent, and V−J < 0.9), using EAZY's rest-frame U, V and J from COSMOS2020
  (`scripts/fetch_cosmos2020_restframe.py`, about 9 MB). Only galaxies above 10^9.5 solar masses are flagged,
  because below that the flags are dominated by faint dwarfs with noisy colours. The option is **off** for
  TDEs because:
  - COSMOS2020 covers only 2 square degrees, so it has just **18** such galaxies at z < 0.5. Reaching the ZTF
    factor of 22 would need a boost of about 40, and those 18 galaxies would then host a large share of all
    nearby TDEs.
  - Hammerstein et al. 2021 found that the ZTF hosts' E+A excess is fully accounted for by their mass, colour
    and concentration, so the green-valley term already covers much of it.

Two of SCOTCH's formulas needed a reading:
- **SLSN:** the published second case, exp(−(log M − 3)), would drop by e^−7 at the boundary, which the
  paper says it avoids; elynx uses exp(−(log M − 10)), which joins smoothly.
- **SN Ic and Ic-BL metallicity:** the paper calls the terms both "logistic" and "Gaussian"; elynx uses
  Gaussians with widths 1/9 and 1/10, as the paper's own formulas imply.

## Where in the galaxy

```yaml
host_model:
  placement: {light_fraction: [0.2, 1.0], hostless_ddlr: 4.0, sizes: hubble}
```

- **`sizes`:** the galaxy size the offset is drawn with. By default it is the galaxy's **Hubble size**
  (`hubble`), converted from COSMOS2020's ground-based size with a fit to 65,154 galaxies that are in both
  catalogues (Hubble sizes are about 0.43 times the ground-based ones). `ground` uses the ground-based size,
  as TRAIN_01–03 did.
- **`light_fraction`:** which part of the galaxy's light the transient is drawn from, for an exponential
  disk. `[0, 1]` follows the light. TDEs use `[0, 0.3]` (the inner 30% of the light) and kilonovae use
  `[0.2, 1]` (never in the inner 20%, for their natal kicks), as in SCOTCH.
- **`hostless_ddlr`:** beyond this many host radii (in the size the offset was drawn with, as in SCOTCH),
  the object is reported **without a host**: its `HOSTGAL_*` columns are empty (−999, photo-z −9),
  as in SCOTCH (4 radii). The true host is still kept in the `SIM_HOST_*` columns.

## How the transient depends on its host

These change the light curve, so for these classes the host is chosen before the light curve is made.

- **`mass_step: {gamma, split}`** (SALT SNe Ia): objects in hosts above `split` (log stellar mass, default 10)
  are `gamma`/2 mag brighter, the others `gamma`/2 fainter (default `gamma` 0.06;
  {ref}`Kelly et al. 2010 <ref-kelly2010>`, {ref}`Sullivan et al. 2010 <ref-sullivan2010>`). Stored as
  `SIM_dM_host`.
- **`dust_mass: true`** (SN Iax, SLSN-I and SNIIn-MOSFIT, whose host dust is drawn separately; the
  HostXT classes already have host dust in their templates): host E(B−V) is scaled by the dust
  attenuation of a star-forming galaxy of that mass relative to one of 10^10 solar masses
  ({ref}`Garn & Best 2010 <ref-garn2010>`), between 0.1 and 3 times. Stored as `SIM_host_dust_scale`.

Objects that end up hostless keep these effects: their host exists, it just isn't matched.

## Noise from the host's light

A transient sitting on a bright galaxy is measured on top of that galaxy's light, which adds noise. With
`host_noise: true` in a run file (off by default; on in the training run file, as ELAsTiCC's
`HOSTLIB_MSKOPT: 2`, but for every survey instead of LSST only):

- the host is a round exponential disk with its catalogue half-light radius (the size `HOSTGAL_DDLR` is
  measured in), centred `HOSTGAL_SNSEP` from the transient;
- its brightness in each band: with host spectra on (`hosts: {sed: true}`, as in the training run file), its
  spectrum (see Host spectra, below) through the band's own filter curve; otherwise its COSMOS2020 u
  to Ks magnitudes, moved to the transient's distance like `HOSTGAL_MAG_*`, read off at the band's mean
  wavelength (straight line in log wavelength, flat beyond u and Ks). Bands outside 912 Å to 6 µm, and hosts
  without a fitted spectrum, use the magnitudes. `elynx add-survey` follows the dataset's own setting;
- the light inside the visit's PSF (its effective area: `psf_footprint` pixels times the pixel size
  squared) is turned into electrons with the visit's zero point, and its square root is added to the
  flux error. The flux gets matching random noise, from its own random numbers.

Each point stores that host light as `SIM_HOSTGAL_PSFFLUXCAL` (FLUXCAL units). Hostless objects get no
host noise. Turning it on also picks the host before the light curve is made, so the object's other
random draws shift (the light curves stay as realistic, they are just different draws). `elynx
add-survey` adds the same noise to new surveys.

In a trial (100 SN Ia and 100 TDE, LSST and ZTF, then Pan-STARRS1 added), the host light inside the PSF
was a median of 52 FLUXCAL in LSST (about r = 23.2 mag) and above 470 for a tenth of the points; the
median LSST flux error rose from 7.99 to 8.16. The noise matters most for faint transients on bright,
nearby hosts.

## Host spectra

With `hosts: {sed: true}` in a run file (on in the training run file), or `elynx add-host-seds -d DIR` for a
dataset that already exists, every object also gets its host galaxy's spectrum, from the far UV to the
near-infrared ([issue #78](https://github.com/Rodot-/elynx/issues/78)).

**How the spectra are made.** Each COSMOS2020 host galaxy is fitted with the 13 EAZY templates
`corr_sfhz_13` ({ref}`Brammer et al. 2008 <ref-brammer2008>`), the set COSMOS2020 used for its EAZY fits:
star-forming and quiescent stellar populations with dust, whose star-formation histories depend on redshift.
The fit is a non-negative sum of the 13 templates at the galaxy's catalogue redshift that best matches its
photometry in up to 37 bands (GALEX FUV and NUV, CFHT u and u\*, Subaru HSC grizy and Suprime-Cam broad,
intermediate and narrow bands, UltraVISTA YJHKs and NB118, Spitzer IRAC 3.6 and 4.5 µm). Before the fit,
fluxes are corrected for Milky Way dust and 5% is added to every error, as photo-z codes do for template
mismatch. Light bluer than Lyman alpha is dimmed by intergalactic gas ({ref}`Madau 1995 <ref-madau1995>`).

**Zero-point corrections.** The templates never match every band exactly, so, as photo-z codes do, each band's
flux is shifted by the median mismatch between the fitted spectra and the photometry (galaxies at S/N above 10
in that band), and the fit is repeated until no shift changes by more than 0.002 mag. Only the band-to-band
part is kept: a smooth curve across wavelength (a cubic in log wavelength) is taken out each time, because the
templates can bend to follow any smooth change, so that part never settles and drifts from pass to pass. The
shifts are anchored so the HSC bands average zero, which keeps the spectra on the flux scale of
`HOSTGAL_MAG_*`. They settled after 5 passes; most bands moved by 0.05-0.15 mag against HSC (the largest:
Suprime-Cam B, -0.19 mag). Each band's shift is stored in the fit file's metadata and in the dataset's
`A_DATASET.json`. `fit_host_seds.py --zp-iterations 0` turns them off.

All 579,676 host galaxies were fitted (3 have fewer than 3 good bands and get no spectrum), with a median of
35 bands each, in under a minute. How well the spectra match:

- **Bands used in the fit:** for galaxies detected at S/N above 10 in a band, the spectrum's flux in that band
  matches the (shifted) measured flux with a scatter of 0.05-0.07 mag (0.09 in IRAC) and offsets of at most
  0.03 mag (0.016 on average over the HSC bands). Without the zero-point corrections the offsets reached
  0.16 mag (IA679), and the HSC bands were 0.07 mag brighter than the spectra on average.
- **The host library's own magnitudes** (`mag_auto`, measured separately from the fitted photometry), for 486
  galaxies brighter than i = 24: offsets of -0.05 to +0.07 mag and a scatter of 0.05-0.10 mag in u to Ks.
- **The 10-magnitude option** matches those 10 magnitudes more closely (they are its inputs), but its spectra
  differ from the 37-band ones by about 0.17 mag (scatter) in the rest-frame UV and optical and 0.48 mag at
  1.6 µm, where the 10 bands don't reach for distant galaxies. Use the 37-band fit when you can.

**From galaxy to object.** The host is the library galaxy moved to the object's true redshift
(`SIM_REDSHIFT_CMB`): its rest-frame spectrum is kept and its brightness changes with the distance. The 13
weights stored for each object already include that change, so

```python
from elynx.hostsed import host_sed, WEIGHT_COLUMNS
fnu = host_sed(row[list(WEIGHT_COLUMNS)].to_numpy(float), row.SIM_REDSHIFT_CMB,
               wave, z_template=row.SIM_HOSTSED_ZTEMPL)   # observed f_nu [µJy] at wave [Å]
```

gives the spectrum the object's host would have. `HOSTGAL_MAG_*` are the catalogue's HSC and UltraVISTA
magnitudes shifted by distance only (no k-correction, no Milky Way dust correction), so they differ a little
from magnitudes measured on this spectrum. For the 9,649 TRAIN_03_dev objects within 0.01 of their library
galaxy's redshift, LSST r measured on the spectra is 0.03 mag brighter than `HOSTGAL_MAG_r` and LSST i 0.01 mag
fainter than `HOSTGAL_MAG_i` (scatter 0.08 and 0.07 mag). Without the zero-point corrections the spectra were
0.04 (r) and 0.08 mag (i) fainter.

**What is stored.**

| Where | What |
|---|---|
| HEAD and DUMP: `SIM_HOSTSED_C00` … `C12` | the 13 template weights, for the object's redshift (-999: no host) |
| HEAD and DUMP: `SIM_HOSTSED_ZTEMPL` | redshift at which to take the templates (the library galaxy's own) |
| `parquet/<stem>_HOSTSED.parquet` | per object (`SNID`), `FNU_UJY`: the observed spectrum, f_nu in µJy, at 250 wavelengths evenly spaced in log from 1000 Å to 5 µm (listed in the file's metadata); NaN without a host |

Hostless objects get the spectrum of their true host (`SIM_HOST_TRUE_OBJID`), since a hostless object has a host
that just isn't matched.

### LePhare's own best fits (`sed_model: lephare`)

With `hosts: {sed: true, sed_model: lephare}` (or `elynx add-host-seds --model lephare`), each COSMOS2020 host's
spectrum is instead rebuilt from the fit COSMOS2020 itself made for its stellar masses
([issue #115](https://github.com/Rodot-/elynx/issues/115)). EAZY stays the default.

- **The templates COSMOS2020 used:** COSMOS2020 ({ref}`Weaver et al. 2022 <ref-weaver2022>`) made its stellar
  masses with LePhare "with the same configuration as COSMOS2015" ({ref}`Laigle et al. 2016 <ref-laigle2016>`).
  That is 12 {ref}`Bruzual & Charlot (2003) <ref-bruzual2003>` templates with a Chabrier IMF:
  - star formation declining exponentially (τ from 0.1 to 30 Gyr) or delayed (τ = 1 and 3 Gyr);
  - solar or sub-solar metallicity;
  - 43 ages.

  The template list and ages are the ones the LePhare data repository names for COSMOS2020.
- **Dust:** the starburst law of {ref}`Calzetti et al. 2000 <ref-calzetti2000>` or a λ^-0.9 curve
  ({ref}`Arnouts et al. 2013 <ref-arnouts2013>`), with E(B-V) from 0 to 0.7.
- **Emission lines:** added from the UV light as in {ref}`Ilbert et al. 2009 <ref-ilbert2009>`: Lyα, [OII],
  Hβ, [OIII], Hα and [NII], with LePhare's line ratios. Lines are added only for galaxies bluer than
  NUV - r = 4, and they are dimmed by the same dust.
- **What the catalogue gives:** each galaxy's best template (`lp_model`), age (`lp_age`), E(B-V) (`lp_dust`) and
  dust law (`lp_attenuation`). elynx rebuilds that spectrum and fits only its brightness: one scale per galaxy,
  against the same 37-band photometry as the EAZY fit.
- **Zero-point corrections:** as for the EAZY fit, each band's flux is shifted by the median mismatch, anchored
  so the HSC bands average zero (settled after 3 passes). COSMOS2020's own LePhare shifts aren't in the
  catalogue. Only the brightness is fitted, so the shifts change only the scale, never the spectrum's shape. They
  are similar in size to the EAZY ones: the near-infrared, IRAC and most Suprime-Cam bands measure 0.05-0.19 mag
  fainter than the spectra predict, relative to HSC. `fit_host_seds_lephare.py --zp-iterations 0` turns them
  off.
- **Hosts without a LePhare fit** (the NSA galaxies below z = 0.12, and the few COSMOS2020 galaxies without one)
  keep their EAZY spectrum, so every host still has one.

All 591,181 galaxies (the host library and the galaxies above z = 4.6) have LePhare values. 591,120 get a
spectrum. The other 61 have fewer than 3 good bands or a fitted brightness of zero, and keep their EAZY spectrum.
The fit takes under 4 minutes on 12 cores.

**How well it matches LePhare.** The fit's brightness gives a stellar mass through the template's
mass-to-light ratio. That mass is 0.014 dex above the catalogue's `lp_mass_best` (median), and 68% of galaxies
are within 0.002-0.024 dex of it, which confirms that the same spectra are being rebuilt. In each band, the
spectra match the (shifted) photometry with a scatter of 0.05-0.10 mag (0.18 in IRAC 4.5 µm), close to the EAZY
fit's 0.05-0.09 mag. For a 1,500-galaxy sample, the rebuilt rest-frame colours agree with LePhare's absolute magnitudes (`lp_mu` … `lp_mk`) to 0.01-0.06 mag in
most bands (0.13 in u), as medians. The larger differences (about 0.3 mag for 5% of galaxies) come mostly from
galaxies LePhare itself fitted poorly: its absolute magnitudes are taken from the measured photometry, not from
the template alone.

**Compared with the EAZY spectra.** In a test run (40 each of SN Ia, SN II and TDE, LSST and ZTF), every
object's host had a LePhare fit. At rest-frame 4000 Å, 6200 Å and 1.6 µm, the LePhare spectra were within 0.03
mag of the EAZY ones (median), with a scatter of 0.13, 0.05 and 0.08 mag.

**What is stored.** The EAZY columns as above, plus:

| Where | What |
|---|---|
| HEAD and DUMP: `SIM_HOSTSED_LP_MODEL` | template number (1-12, `lp_model`); -999: no LePhare fit |
| HEAD and DUMP: `SIM_HOSTSED_LP_AGE` | age [yr] (`lp_age`) |
| HEAD and DUMP: `SIM_HOSTSED_LP_EBV` | E(B-V) (`lp_dust`) |
| HEAD and DUMP: `SIM_HOSTSED_LP_LAW` | dust law: 0 Calzetti et al. 2000, 1 λ^-0.9 (`lp_attenuation`) |
| HEAD and DUMP: `SIM_HOSTSED_LP_SCALE` | brightness scale, already for the object's redshift |

The `HOSTSED` file holds the LePhare spectrum where these columns are set, and the EAZY spectrum otherwise. In
code, `elynx.hostsed.row_spectrum(row, wave)` does the same for one HEAD row.

**Making the fit.** Once, after the EAZY fit's photometry is there:

```bash
python scripts/fetch_lephare_bc03.py      # templates (55 MB) and each galaxy's LePhare values from IRSA
python scripts/fit_host_seds_lephare.py   # writes hosts/cosmos2020_lephare_seds.parquet
```

**Where the spectra are used** ([issue #116](https://github.com/Rodot-/elynx/issues/116)):

- **Host noise** (above), when the run makes spectra. In a test run (20 SN Ia and 20 TDE, LSST and ZTF), the
  host light under the object moved per object by a median of 0.00-0.05 mag in r to y against the magnitude
  interpolation, and by -0.01 to +0.14 mag (scatter 0.16-0.29 mag) in u and g, where the straight line between
  the catalogue magnitudes is roughest. Nothing else changed for the same objects. As with turning host noise on,
  the extra noise changes which objects pass the trigger, so a seeded run keeps a slightly different set.
- **Host pictures** ({doc}`host_images`): each band's brightness comes from the spectrum through the survey
  card's filter curve when the dataset has spectra (`band_flux="auto"`, the default).

**Making the fit.** Once, after the host library:

```bash
python scripts/fetch_cosmos2020_photometry.py   # 37 bands for the host library, about 60 MB
python scripts/fit_host_seds.py                 # writes hosts/cosmos2020_seds.parquet
```

`fit_host_seds.py --bands stored` fits only the 10 magnitudes already in the host library (an assumed 0.05
mag error each), when the 37-band photometry isn't available; it writes `cosmos2020_seds_stored.parquet`,
which `elynx add-host-seds --fit` can use.

## Which hosts get a spectroscopic redshift

By default (`hosts.specz.model: simple`), a host brighter than r = 22.5 gets a spec-z with a 50% chance
(`mag_limit`, `efficiency`), anywhere on the sky and whatever the light curve looked like.

`model: tides` follows the host-redshift programme of TiDES, the 4MOST Time-Domain Extragalactic Survey
([Frohmaier et al. 2025](#ref-frohmaier2025), Sec. 3.5). The training run file uses it. A host gets a spec-z only
if all of these hold:

1. **4MOST can see it:** Dec < +5° and more than 15° from the Galactic plane (`dec_max`, `b_min`). TiDES gives no
   footprint limits; 4MOST at Paranal tiles the southern extragalactic sky (about 18,000 deg²).
2. **The transient passed TiDES's selection** in LSST's g, r, i and z data (`survey`, `bands`):
   - detected above 5σ in at least 3 bands over at least 2 nights (`nsigma`, `nbands`, `nnights`);
   - brightened and then faded in at least 2 bands, so its brightest detection has a fainter one before and after
     it (`nrise_fall`);
   - then undetected in LSST for at least 50 days while LSST kept observing it (`faded_days`).
3. **The host is bright enough:** r ≤ 24 (`mag_max`).
4. **The spectrum worked:** a chance of 1 / (1 + exp((r − 23.5) / 0.3)), which is 50% at r = 23.5 (`m50`, `tau`).
   TiDES assumes every host reaching its signal-to-noise limit gives a redshift, without a curve for hosts. The
   numbers here are ours: 4MOST reaches r = 22.5 galaxies in one hour, and TiDES stacks visits. The curve's shape
   is the one TiDES fits to its live spectra (its Eq. 2, which has m50 = 21.7 and τ = 0.2 for those).

`SIM_SPECZ_SELECTED` is 1 when steps 1 and 2 pass, before the host brightness and the success chance. The
selection uses the light curve as stored, so a `window` that keeps fewer than 50 days after the last detection
means no host passes step 2.

`model: elasticc` gives objects the redshift information ELAsTiCC's objects have
([issue #135](https://github.com/Rodot-/elynx/issues/135)). It reads the three efficiency files of PLAsTiCC
([Kessler et al. 2019](#ref-kessler2019), Sec. 6), which ELAsTiCC used under other names
(`PLASTICC_ORIGINAL_*`; that they are the same files is assumed, see
[issue #141](https://github.com/Rodot-/elynx/issues/141)). `python scripts/fetch_plasticc_searcheff.py` downloads them.

1. **Deep field or not** (`SIM_LSST_DDF`): within 1.75° of one of LSST's six deep-field pointings (COSMOS, ECDFS,
   XMM-LSS, ELAIS-S1 and the two EDFS pointings; centres measured from the Rubin cadence), `ddf_radius`. With
   `ddf_by: visits`, an object is in a deep field when LSST visits it at least once a day on average over its light
   curve (`ddf_visits_per_day`). On TRAIN_03_dev the two rules agree on 164 of the 165 objects found by position;
   the visit rule adds 88 more just outside the circles.
2. **The transient is classified from its own spectrum** (`SIM_SPEC_CONFIRMED`, `spec_confirm`) with a chance that
   depends on its true peak magnitude in LSST's i band (`SIM_PEAKMAG_LSST_i`, from the noiseless curve): 100% to
   i = 20.7, 50% at about 22.2, none past 24.2 (DES's curve made 0.2 mag deeper), times a factor per class. The
   factors are ELAsTiCC's (`SEARCHEFF_SPEC_SCALE` in its public run file), set by broad class: SN Ia 0.003, other
   supernovae and SLSNe 0.008, TDE 0.2, kilonovae 1.0, and 0 for ILOT, CART and PISN (ELAsTiCC never classified
   those). elynx's own broad classes (fast transients, SLSN-II) get 0.008. A class file can set its own
   `spec_confirm_factor`, and a run file `class_factors: {CLASS: factor}`. A classified object takes its redshift
   from its own spectrum.
3. **The host gets a spec-z** with a chance that depends only on the true redshift: in the wide survey 100% below
   z = 0.02, about 7% at z = 0.1–0.25, 2% at 0.5 and none past 0.9; in the deep fields about 80% to z = 0.35, 50% at
   0.55 and none past 1.3 ("from J. Newman's 4MOST projections").

The redshift then comes from the transient's spectrum, else the host's spec-z, else the photo-z
(`REDSHIFT_FINAL_SOURCE`: `specz_confirmed`, `specz`, `photoz`). `scatter` and `outlier_fraction` work as for the
other models. Each object draws from its own random numbers, so `elynx add-specz -d DIR` gives a finished dataset
exactly what a new run with `model: elasticc` would (a test checks this). It rewrites only the redshift columns
and adds the three new ones.

Share of TRAIN_03_dev's 28,554 objects with a spectroscopic redshift (elasticc and tides computed without changing
the dataset; tides with its own random numbers):

| Model | Any spec-z redshift | z < 0.1 | 0.1–0.3 | 0.5–1 | Kilonovae classified |
|---|---|---|---|---|---|
| `simple` (as stored) | 31.3% | 43% | 42% | 23% | — |
| `tides` | 10.3% | 13% | 16% | 7% | — |
| `elasticc` | 4.6% (host 4.3%, classified 0.5%) | 40% | 8% | 1% | 42% |

The training run file keeps `tides`, which follows 4MOST's newer survey plan.

## New columns

With `class_models` on, every object also has:

| Column | Meaning |
|---|---|
| `SIM_HOSTLESS` | 1 if reported without a host |
| `SIM_HOST_TRUE_OBJID` | the true host's COSMOS2020 id, also for hostless objects |
| `SIM_HOST_LOGMASS`, `SIM_HOST_LOGSSFR`, `SIM_HOST_LOGOH` | the true host's log stellar mass, log sSFR [per year] and 12 + log(O/H) |
| `SIM_HOST_RE_PLACE` | the half-light radius [arcsec] the offset was drawn with |

## Nearby and distant galaxies

COSMOS2020 ({ref}`Weaver et al. 2022 <ref-weaver2022>`) is deep but covers only 1.5 square degrees. Two
additions (issue #67) cover the redshifts where that isn't enough.

**Above z = 4.6.** The host library used to stop at z = 4.6. A second file,
`hosts/cosmos2020_hostlib_highz.parquet`, adds the 11,505 COSMOS2020 galaxies from z = 4.6 to 9.8. At these
redshifts galaxies fade in the i band (their light below the Lyman break is absorbed on the way), so a galaxy
counts if it is brighter than 27 in i **or** in y; the old i-only cut kept just 93 of 922 galaxies at
z = 6–7. Their host spectra are fitted like the others (11,504 fit). The file is used whenever it exists
(setting `hosts.highz_library`; `null` turns it off). It is read after the main file, so hosts of objects
below z ≈ 4.4 are drawn exactly as before; above that, hosts now come from within 0.05–0.1 of the object's
redshift instead of from z < 4.6.

**Nearby: the NASA-Sloan Atlas.** Below z ≈ 0.1, COSMOS2020's small patch of sky holds almost no bright
galaxies: hosts drawn by stellar mass at z = 0.03–0.06 had a median of 10^7.9 solar masses. With

```yaml
hosts: {nearby: nsa}
```

(on in the training run file) galaxies from the NASA-Sloan Atlas ({ref}`Blanton et al. 2011
<ref-blanton2011>`) join the library:

- **Which galaxies:** NSA galaxies between z = 0.001 and 0.15 brighter than r = 17.77 (the SDSS spectroscopic
  limit), in the 8,584 square degrees where the NSA is complete (1-degree cells holding at least 20 of
  them): 555,424 galaxies.
- **Each galaxy counted once:** for an object at redshift z, a galaxy that would be brighter than r = 17.77 at
  z comes from the NSA, and a fainter one from COSMOS2020. Each counts per unit of its catalogue's sky area,
  so the two act as one catalogue that has both the rare bright galaxies and the faint ones. Above
  `nearby_zmax` (0.12) only COSMOS2020 is used.
- **Masses and star formation on the COSMOS2020 scale:** each NSA galaxy's g, r, i and z fluxes are fitted
  with the same 13 templates. It gets the average mass-to-light ratio and specific star-formation rate of
  the 50 COSMOS2020 galaxies (z 0.02–0.5) with the most similar rest-frame g − r, r − i, i − z and M_r.
  On COSMOS2020 itself this recovers masses to 0.08 dex; the NSA masses come out 0.1 dex below the NSA's
  own, and the share of passive galaxies (log sSFR < −11.5) matches COSMOS2020's: 24% at 10^10 solar
  masses (COSMOS2020 25%) and 48% at 10^10.5 (46%). Colours alone weren't enough (12% passive at
  10^10.5); adding M_r fixed it. The NSA's u band is left out: its u − g colours come out 0.3 mag bluer than
  COSMOS2020's for galaxies of the same mass.
- **Magnitudes, sizes, spectra:** the library's magnitudes (CFHT u, HSC grizy, UltraVISTA YJHKs) come from the
  fitted spectrum, so the u and near-infrared ones are extrapolated. Sizes are the NSA's half-light radii, used
  as measured (the ground-to-Hubble size relation is for galaxies up to about 5 arcsec). Host spectra come from
  the same fit (`hosts/nsa_seds.parquet`, read with the COSMOS2020 ones).

Hosts drawn by stellar mass (`weighting: mass`), median log mass:

| Redshift | COSMOS2020 only | With the NSA | Share of hosts from the NSA |
|---|---|---|---|
| 0.003–0.01 | 7.7 | 10.6 | 97% |
| 0.01–0.03 | 7.4 | 10.6 | 97% |
| 0.03–0.06 | 7.9 | 10.7 | 96% |
| 0.06–0.1 | 9.2 | 10.7 | 85% |
| 0.1–0.13 | 9.6 | 10.2 | 43% |
| 0.13–0.2 | 10.0 | 10.0 | 0% |

Build it with `python scripts/fetch_ghost.py --only nsa` (2.5 GB) and `python scripts/build_nsa_hosts.py`
(about a minute). Limits:

- **z = 0.13–0.2:** beyond the NSA, COSMOS2020 still has few massive galaxies (median 10^10.0 against 10^10.7
  nearer), so there is a step at z ≈ 0.12. A wider survey (for example GAMA) would close it.
- **Pictures:** NSA hosts are outside the COSMOS field, so `add-real-host-images` has no image of them, and
  `add-host-images` draws each from a look-alike COSMOS galaxy stretched at most 4 times: the biggest nearby
  galaxies come out smaller than they are.

## Matching GHOST

GHOST ({ref}`Gagliano et al. 2021 <ref-gagliano2021>`) lists the host galaxies of 16,228 real transients with
their Pan-STARRS1 photometry. The option `grid: ghost_snia` (or `ghost_snii`, `ghost_snibc`) weights each
galaxy by how much more often a galaxy of its brightness and colour hosts that class:

```yaml
host_model: {base: uniform, grid: ghost_snia}
```

How the weights were made (`scripts/build_ghost_grids.py`, stored in `src/elynx/ghost_grids.json`):

1. **GHOST hosts:** the 6,185 hosts with a transient redshift below 0.1, fitted with the same 13 templates as
   our host spectra (see [Host spectra](#host-spectra)) to get each one's rest-frame brightness (M_r) and
   colour (g − r). 5,891 fit well: 4,024 SN Ia, 1,508 SN II (II, IIP, IIn, IIb) and 359 SN Ib/c hosts.
   Classes marked uncertain in GHOST are left out.
2. **Galaxies in general:** 372,206 galaxies from the NASA-Sloan Atlas ({ref}`Blanton et al. 2011
   <ref-blanton2011>`) between z = 0.005 and 0.1, fitted the same way. Each counts as 1/V_max (the volume in
   which it would still be brighter than r = 17.77), so faint galaxies count as often as they really occur.
3. **The weight:** hosts ÷ galaxies in cells of 0.5 mag in M_r and 0.1 mag in g − r, smoothed by one cell,
   scaled so the average galaxy has weight 1, and capped at 100. Cells with almost no NSA galaxies take the
   value of the nearest filled cell.
4. **Faint galaxies:** the NSA sees too few galaxies fainter than M_r = −15.25 (fewer than 200 per row) to
   measure the weight there. Fainter rows, and galaxies fainter than the grid, take the weight of that row times
   the galaxy's light relative to it, as a supernova's chance of happening in a galaxy follows its size.
   Without this, COSMOS2020's huge number of faint dwarfs took most of the draws.

Our galaxies get M_r and g − r from their own host spectra, so the option needs the host-spectrum fit
(`scripts/fit_host_seds.py`); galaxies without one get weight 0. The weight of an SN Ia host rises about
100 times from M_r = −15 to −22; SN II and Ib/c hosts lean less to bright galaxies and more to blue ones.

**Checks:**

| Class | GHOST hosts: M_r (10%, 50%, 90%) | NSA weighted by the grid | GHOST g − r (10%, 50%, 90%) | NSA weighted |
|---|---|---|---|---|
| SN Ia | −21.81, −20.34, −17.33 | −21.86, −20.30, −17.37 | 0.19, 0.53, 0.77 | 0.22, 0.53, 0.74 |
| SN II | −21.36, −19.47, −16.56 | −21.39, −19.43, −16.62 | 0.06, 0.41, 0.84 | 0.14, 0.41, 0.71 |
| SN Ib/c | −21.46, −19.74, −16.70 | −21.49, −19.67, −16.79 | 0.11, 0.42, 0.77 | 0.16, 0.42, 0.71 |

Smoothing trims the reddest 10% of SN II and Ib/c hosts (by about 0.1 mag).

Hosts drawn with the grids (with `nearby: nsa` below z = 0.1), M_r and g − r at the 10th, 50th and 90th
percentiles:

| Redshift | Grid | M_r | g − r | GHOST M_r | GHOST g − r |
|---|---|---|---|---|---|
| 0.005–0.03 | `ghost_snia` | −21.78, −20.46, −18.32 | 0.27, 0.56, 0.74 | −21.81, −20.34, −17.33 | 0.19, 0.53, 0.77 |
| 0.03–0.1 | `ghost_snia` | −21.90, −20.46, −16.94 | 0.23, 0.53, 0.74 | | |
| 0.005–0.03 | `ghost_snii` | −21.43, −19.84, −17.64 | 0.18, 0.45, 0.72 | −21.36, −19.47, −16.56 | 0.06, 0.41, 0.84 |
| 0.03–0.1 | `ghost_snii` | −21.45, −19.53, −16.40 | 0.19, 0.40, 0.71 | | |

Further out (COSMOS2020 only), medians of M_r and g − r:

| Redshift | Mass model (`base: mass`) | `ghost_snia` | `ghost_snii` |
|---|---|---|---|
| 0.1–0.3 | −20.4, 0.66 | −19.4, 0.41 | −19.0, 0.32 |
| 0.3–0.6 | −21.7, 0.70 | −20.2, 0.38 | −19.3, 0.25 |
| 1–2 | −22.3, 0.54 | −20.5, 0.14 | −20.1, 0.09 |

**Limits:**

- **Below z ≈ 0.1** use `nearby: nsa`: COSMOS2020 alone has almost no bright galaxies there, so drawn hosts
  are dwarfs whatever the weights (median M_r −17 with the SN Ia grid).
- **Higher redshift:** the grid is measured at z < 0.1 and used unchanged at all redshifts. Galaxies were
  brighter and bluer in the past, so drawn hosts at z > 0.3 are bluer than GHOST's (median g − r 0.38 for
  SN Ia at z 0.3–0.6, against 0.53).
- **Bright hosts:** at the same stellar mass, GHOST SN Ia hosts are 0.1–0.2 mag fainter than NSA galaxies
  below 10^10.5 solar masses, and 0.3–0.9 mag fainter above it. Pan-STARRS's Kron magnitudes likely miss
  light in large nearby galaxies, which makes the grid slightly underweight the brightest galaxies.

## A trial

100 objects in each of 10 classes, with host models (blue) and from TRAIN_03_dev without them (grey),
made with `scripts/check_host_models.py`:

![Hosts in stellar mass and specific star formation, per class](_static/host_models_trial.png)

| Class | Median log M*, before | With host models | Passive hosts, before | With | Hostless |
|---|---|---|---|---|---|
| SNIa-SALT3 | 10.11 | 10.14 | 12% | 16% | 1% |
| SNIa-91bg | 10.45 | 10.71 | 33% | 57% | 0% |
| SNIax | 9.59 | 9.58 | 0.1% | 1% | 1% |
| SNII-Templates | 9.69 | 9.88 | 0.2% | 0% | 0% |
| SNIc+HostXT_V19 | 9.71 | 10.47 | 0.1% | 0% | 1% |
| SNIcBL+HostXT_V19 | 9.74 | 9.52 | 0.3% | 0% | 3% |
| SLSN-I-Magnetar | 9.95 | 8.85 | 0% | 3% | 0% |
| LFBOT-Magnetar | 10.01 | 8.65 | 0% | 4% | 0% |
| TDE (before the green-valley term) | 10.63 | 10.75 | 30% | 26% | 0% |
| KN_B19 | 8.64 | 8.59 | 14% | 19% | 3% |

Median metallicity is 8.57 for SN Ic-BL hosts against 8.86 for SN Ic. The median offset is 0.43 host radii
for TDEs and 1.23 for kilonovae, against about 1 for the others.

## Not done yet

- **Brightest regions:** long GRBs and SLSNe sit on the brightest parts of their hosts. That needs each
  galaxy's light pixel by pixel; it is planned with the host images.
- **SNe Ia following the old stars:** COSMOS2020 has no bulge–disk split, so all classes use one disk.
- **AGN** aren't simulated yet ({doc}`roadmap`).
- **Matching observed host samples (GHOST):** the common classes use SCOTCH's formulas, not hosts matched to
  the GHOST catalogue, because GHOST lists brightness and colours rather than masses and star formation
  ([issue #67](https://github.com/Rodot-/elynx/issues/67)).
- **Post-starburst TDE hosts:** the `psb_boost` option exists but is off, because COSMOS2020 has too few
  such galaxies at low redshift (above). A wider host catalogue, or host concentration (Sérsic index), would
  allow it.
