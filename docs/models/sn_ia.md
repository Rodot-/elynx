# Type Ia supernovae

Thermonuclear explosions of white dwarfs. Normal SNe Ia are the best-modelled transients, so this family has the
most model variants: five models of the same normal population (SALT3, SALT2, BayeSN, Hsiao, SNEMO), which share
one rate, plus the peculiar subtypes and lensed SNe Ia.

**Shared choices.**

- **Brightness:** the normal SN Ia variants are all tuned to the brightness of the SALT3 population before dust,
  so that a classifier sees the same population drawn with different models (see {ref}`models-luminosity`).
- **Rate:** the five normal variants are members of the `SNIa-normal` rate group and split the ELAsTiCC2 SN Ia
  rate equally, so adding a variant does not add SNe Ia to the sky. SNIa-91bg and SNIa-91bg-Nugent share the
  `SNIa-91bg` group in the same way.
- **Hosts:** SNe Ia come from both old and young stars, so most use `mass+sfr`. With per-class host models on,
  the SALT classes also get the SN Ia mass step and the stretch–mass relation (see {doc}`../hosts`).

(model-snia-salt3)=
## SNIa-SALT3

**What it is.** The SALT3 spectral model ({ref}`Kenworthy et al. 2021 <ref-kenworthy2021>`) in its near-infrared
extension, SALT3-NIR ({ref}`Pierel et al. 2022 <ref-pierel2022>`; sncosmo `salt3-nir`), covering 2,000–20,000 Å.
This is the model ELAsTiCC2 used.

**Choices and why.**

- `MB`, `alpha`, `beta`, `sigma_int`: the standard Tripp-relation values ELAsTiCC2 used (−19.365, 0.14, 3.1,
  0.10 mag).
- `x1`, `c`: the asymmetric Gaussians of {ref}`Scolnic & Kessler (2016) <ref-scolnic2016>` for the G10 scatter
  model and high-redshift sample, as in ELAsTiCC2.
- `window_rest`: −100 to +300 days around B-band peak, ELAsTiCC2's `GENRANGE_TREST`.
- No `host_dust`: SALT's colour `c` already includes the effect of host dust.

**Options.** `model.source` can be any SALT3 version sncosmo knows; every population setting can be changed.

**Limits.** SALT3-NIR covers −20 to +50 days around peak; outside that range elynx fades the flux (see
{ref}`models-time`). The ultraviolet below 2,000 Å (rest frame) is not modelled.

```{class-settings} SNIa-SALT3
```

(model-snia-salt2)=
## SNIa-SALT2

**What it is.** SALT2 ({ref}`Guy et al. 2007 <ref-guy2007>`), in its retrained K21 version (sncosmo `salt2`): the
model of most SN Ia cosmology before SALT3. A model variant of SNIa-SALT3.

**Choices and why.** The same population as SNIa-SALT3 (same `MB`, `alpha`, `beta`, `x1`, `c`), so the only
difference between the two classes is the model.

**Options.** `model.source: salt2-extended` covers 1,700–25,000 Å; `salt2-4` is the older release.

**Limits.** `salt2` covers only about 2,000–9,200 Å in the rest frame, so infrared bands at higher redshift get no
flux and are dropped.

```{class-settings} SNIa-SALT2
```

(model-snia-bayesn)=
## SNIa-BayeSN

**What it is.** BayeSN ({ref}`Mandel et al. 2022 <ref-mandel2022>`, M20 model), a hierarchical SN Ia model that
separates the light-curve shape `theta`, intrinsic colour and host dust. Computed with LightCurveLynx's
`BayesnModel`; elynx uses a cached, faster version of its spline that gives the same numbers.

**Choices and why.**

- `MB`: −19.6 at `theta` = 0 and no dust, the median brightness of the SALT3 population before dust
  (−19.365 − α⟨x1⟩ + β⟨c⟩), so this class matches SNIa-SALT3.
- `theta` ~ N(0, 1): the M20 population.
- `Rv` = 2.9: the M20 population ({ref}`Mandel et al. 2022 <ref-mandel2022>` give $R_V$ = 2.9 ± 0.2).
- `tau_Av` = 0.252: the population of the later W22 training ({ref}`Ward et al. 2023 <ref-ward2023>`), not of M20,
  whose model file gives 0.329. It was first labelled "M20" by mistake (found in #92). It is kept so new runs match
  TRAIN_02 and TRAIN_03.
- `phase_range` −10 to +40 days: the M20 spline's knots. Outside them the model's spline diverges in the blue and
  made distant BayeSN objects detectable when they should not be, so elynx uses `time_extrapolation` instead
  (a 0.3 mag/day rise before −10 days, a 0.025 mag/day fade after +40 days, close to the SN Ia radioactive tail).

**Limits.** No flux outside 1,000–25,000 Å in the rest frame (the template's range); see {doc}`../classes` for
why.

```{class-settings} SNIa-BayeSN
```

(model-snia-hsiao)=
## SNIa-Hsiao

**What it is.** The single spectral template of {ref}`Hsiao et al. (2007) <ref-hsiao2007>` (sncosmo `hsiao`,
version 3). Every object has the same shape; only brightness and dust vary. Useful as the simplest possible SN Ia
model.

**Choices and why.** `normalize` mean −19.6: the median SALT3-population brightness before dust; width 0.15 mag.
Host dust: an exponential with $\tau$ = 0.329 and $R_V$ = 2.9, the BayeSN M20 population (see {ref}`models-dust`).

**Limits.** No variety in light-curve shape or colour apart from dust.

```{class-settings} SNIa-Hsiao
```

(model-snia-snemo)=
## SNIa-SNEMO

**What it is.** SNEMO7 ({ref}`Saunders et al. 2018 <ref-saunders2018>`; sncosmo `snemo7`), built from
SNfactory spectrophotometry. Each object takes the published shape coefficients of one of 171 real SNfactory
supernovae (fetched once by `scripts/fetch_snemo_coeffs.py`), so the population follows real SNe Ia.

**Choices and why.**

- `sigma_int` = 0.1 mag: SNEMO7's total dispersion in the paper.
- Colour term set to 0: the published table has no colour value per supernova, so colour comes from host dust, as
  for SNIa-Hsiao (agreed on PR #72).
- `extend: salt3-nir`: SNEMO only covers 3,305–8,586 Å, so outside that range SALT3-NIR is joined on, scaled to
  meet SNEMO at each edge. Inside the range SNEMO is unchanged.

**Options.** `extend: none` keeps SNEMO optical-only, as published; bands outside its range are then dropped.

**Limits.** The data behind SNEMO reach +46 days; sncosmo's file goes to zero flux by +60 days (the authors'
choice). The joined ultraviolet and infrared are SALT3-NIR's shape, not SNEMO's.

```{class-settings} SNIa-SNEMO
```

(model-snia-91t-nugent)=
## SNIa-91T-Nugent

**What it is.** SN 1991T-like (over-luminous) SNe Ia, from the Nugent template (sncosmo `nugent-sn91t`;
{ref}`Nugent et al. 2002 <ref-nugent2002>`).

**Choices and why.** About 9% of SNe Ia are 1991T-like ({ref}`Li et al. 2011 <ref-li2011>`), so the rate is the SN Ia rate times
0.09. Brightness N(−19.6, 0.2) and host dust as the other template SN Ia variants. The template's phase 0 is its
start (peak near +20 days), hence `window_rest` from −10 days.

**Limits.** One template: no variety in shape.

```{class-settings} SNIa-91T-Nugent
```

(model-snia-03fg)=
## SNIa-03fg

**What it is.** 03fg-like ("super-Chandrasekhar") SNe Ia: luminous SNe Ia with slowly declining light curves
({ref}`Taubenberger 2017 <ref-taubenberger2017>`), made with SALT3-NIR.

**Choices and why.**

- **Brightness and shape:** {ref}`Ashall et al. (2021) <ref-ashall2021>` find peak −21 < M_B < −19 and
  Δm15(B) < 1.3 mag in 13 such SNe. x1 is uniform from 0 to 3 (Δm15(B) about 1.1 to 0.7 by the
  {ref}`Guy et al. (2007) <ref-guy2007>` relation; SALT3 stops at x1 = 3), and M_B = −19.7 with a 0.4 mag spread
  before the x1 and c terms. That puts the median of the population at M_B ≈ −20.0. Objects that pass the trigger
  are brighter (median −20.2 in a 60-object trial), because brighter objects are seen farther.
- **Colour:** as normal SNe Ia (the SNIa-SALT3 distribution), since Ashall et al. find that in B and V they look
  like normal SNe Ia.
- **Rate:** 32 ± 12 per Gpc³ per year, 0.12% of SNe Ia, from ASAS-SN ({ref}`Desai et al. 2026 <ref-desai2026>`),
  on the SNIa-SALT3 redshift shape. The ZTF volume-limited share is higher, 0.8 ± 0.2%
  ({ref}`Dimitriadis et al. 2025 <ref-dimitriadis2025>`); scale the rate up to use it.
- **Hosts:** weighted by star formation, our choice; no mass step.

**Limits.** SALT3 wasn't trained on 03fg-like SNe. It gives a normal SN Ia's near infrared, but 03fg-like SNe
have only one i-band peak and are at least 1 mag brighter in J and H, peaking later (Ashall et al. 2021). Their
UV excess isn't modelled either.

```{class-settings} SNIa-03fg
```

(model-snia-91bg)=
## SNIa-91bg

**What it is.** SN 1991bg-like (faint, fast, red) SNe Ia from the PLAsTiCC SIMSED grid, as in ELAsTiCC2.

**Choices and why.** The `stretch` and `color` weights and the rate (3 × 10⁻⁶ (1 + z)^1.5) are ELAsTiCC2's.
These come from old stellar populations, so hosts are weighted by mass, and with per-class host models on,
star-forming hosts are faded out (`ssfr_taper` above log sSFR −11.5).

```{class-settings} SNIa-91bg
```

(model-snia-91bg-nugent)=
## SNIa-91bg-Nugent

**What it is.** The Nugent 1991bg-like template (sncosmo `nugent-sn91bg`), a model variant of SNIa-91bg that
shares its rate.

**Choices and why.** Brightness N(−17.4, 0.4), close to the peak brightness of the SNIa-91bg class (mean
M_B ≈ −17.3, see {ref}`classes <checks-peak>`). No host dust, like SNIa-91bg in ELAsTiCC2.

**Limits.** One template: no variety in shape.

```{class-settings} SNIa-91bg-Nugent
```

(model-sniax)=
## SNIax

**What it is.** SNe Iax (faint, slow-expanding SNe Ia relatives) from the PLAsTiCC SIMSED grid, as in ELAsTiCC2.

**Choices and why.** Host dust and rate (6 × 10⁻⁶ with the Madau & Dickinson shape) are ELAsTiCC2's: an
exponential $\tau$ = 1.7 plus a Gaussian core of width 0.6. SNe Iax prefer star-forming hosts, so hosts are
weighted by star formation.

```{class-settings} SNIax
```

(model-snia-lensed)=
## SNIa-Lensed

**What it is.** SNe Ia strongly lensed by a foreground galaxy: the SNIa-SALT3 population, split into 2 or 4
images that are not resolved, so the observed flux is the sum of the images, each magnified and delayed.

**Choices and why.**

- **Targets:** the published numbers describe lensed SNe that LSST would *find*: 30% quads
  ({ref}`Oguri & Marshall 2010 <ref-oguri2010>`), a median total magnification of 6 and a median longest delay of
  25 days ({ref}`Goldstein et al. 2019 <ref-oguri2010>`). elynx draws the lensing before its own trigger, so the
  inputs are set so that the **kept** objects have these medians.
- **Inputs:** 70% doubles and 30% quads (`quad_fraction`); total magnification log-normal with median 5.1
  (0.25 dex, at least 2); the delay of doubles log-normal with median 39 days (0.4 dex); quads with delays up to a
  log-normal maximum with median 8 days (Oguri & Marshall give about 1 day to about a month, but no median, so that
  median is our choice).
- **Check:** with the ELYNX_FULL_01 trigger (LSST or ZTF) and the rate below, 3,000 kept objects had 30.5% quads, a
  median magnification of 6.11 and a median longest delay of 23.7 days (about ±0.1 and ±0.8 from resampling). The
  trigger favours magnified objects only mildly (5.1 → 6).
- **Calibrating again:** `scripts/calibrate_lensing.py` finds new inputs from one run with wide inputs, for
  example after a change of trigger or surveys.
- Rate: the SN Ia rate times the chance of being multiply imaged by a galaxy, which grows with distance:
  1.5 × 10⁻⁴ at z = 1 and 5.6 × 10⁻⁴ at z = 2 (`lensing: {model: sis}`; {doc}`../rates`). It uses the lens galaxy
  population of {ref}`Oguri & Marshall (2010) <ref-oguri2010>`. Lensed SNe Ia matter mostly for deep,
  high-redshift surveys. The kept objects have a median redshift of 0.65.

**Options.** `lensing:` can be switched on for any class.

**Limits.** The lens galaxy's own light is not added, and images are never resolved.

```{class-settings} SNIa-Lensed
```
