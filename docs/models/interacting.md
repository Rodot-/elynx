# Interacting supernovae

Supernovae whose ejecta run into gas the star shed before it exploded (circumstellar material, CSM). The
collision turns motion into light, so these can be bright and long-lived. Type IIn show hydrogen in the CSM,
Type Ibn helium, Type Icn neither.

**Shared choices.**

- **Rates:** fractions of the {ref}`Strolger et al. (2015) <ref-strolger2015>` core-collapse rate (2.35% for the
  three IIn classes, as in ELAsTiCC2).
- **Hosts:** star-forming galaxies; with per-class host models on, the SCOTCH SN II formula for IIn and the Ib
  formula for Ibn, Icn and the CSM-shock class (see {doc}`../hosts`).
- **The redback classes** (SNIbn-CSM, SNIcn-CSM, SNIb-CSMShock) each compute 400 light curves from their priors
  with {ref}`redback <ref-sarin2024>`, reject draws whose peak falls outside `peak_absmag_range`, and dim the flux
  below 3,000 Å as a stand-in for line blanketing (`uv_cutoff`, the same cut as SLSN-I-Magnetar, from
  {ref}`Nicholl et al. 2017 <ref-nicholl2017>`; our choice for these classes, not energy-conserving). Their priors are listed in each
  file; where a published sample constrains one, the file names it, and the rest are our choices.
- **Host dust:** WV07, as for the other core-collapse classes.

(model-sniin-mosfit)=
## SNIIn-MOSFIT

**What it is.** The SN IIn model of PLAsTiCC ({ref}`Kessler et al. 2019 <ref-kessler2019>`), made with MOSFiT
({ref}`Guillochon et al. 2018 <ref-guillochon2018>`), in SIMSED format, as in ELAsTiCC2.

**Choices and why.** WV07 host dust and the rate from ELAsTiCC2. Phase 0 is the explosion, so `window_rest`
starts 100 days before it. With per-class host models on, host dust is scaled with host mass (`dust_mass`).

**Brightness cap.** Peaks brighter than M_B = −20 are drawn again (`peak_absmag_max`); those objects are
simulated as SLSN-II instead ({ref}`model-slsn-ii-csm`), and the rate is lowered by the same share (0.4%).

```{class-settings} SNIIn-MOSFIT
```

(model-sniin-hostxt-v19)=
## SNIIn+HostXT_V19

**What it is.** The Type IIn templates of {ref}`Vincenzi et al. (2019) <ref-vincenzi2019>`, corrected for their
hosts' dust, as in ELAsTiCC2.

**Choices and why.** ELAsTiCC2's template list, offsets, scatter, weights and rate; no extra host dust. Mean peak
M_B ≈ −18.7, matching {ref}`Richardson et al. (2014) <ref-richardson2014>`.

**Brightness cap.** Peaks brighter than M_B = −20 are drawn again (`peak_absmag_max`); those objects are
simulated as SLSN-II instead ({ref}`model-slsn-ii-csm`), and the rate is lowered by the same share (16.6%).

```{class-settings} SNIIn+HostXT_V19
```

(model-sniin-nugent)=
## SNIIn-Nugent

**What it is.** The Nugent IIn template (sncosmo `nugent-sn2n`; {ref}`Nugent et al. 2002 <ref-nugent2002>`), a
model variant.

**Choices and why.** Peak brightness N(−18.5, 1.0), close to the {ref}`Richardson et al. (2014)
<ref-richardson2014>` luminosity function; WV07 host dust;
the IIn rate.

**Brightness cap.** Peaks brighter than M_B = −20 are drawn again (`peak_absmag_max`); those objects are
simulated as SLSN-II instead ({ref}`model-slsn-ii-csm`), and the rate is lowered by the same share (6.5%).

**Limits.** One template, where real SNe IIn vary a lot in shape and duration.

```{class-settings} SNIIn-Nugent
```

(model-snibn-csm)=
## SNIbn-CSM

**What it is.** SNe Ibn: ejecta hitting helium-rich CSM, from redback's `csm_interaction` model
({ref}`Chatzopoulos et al. 2012 <ref-chatzopoulos2012>`).

**Choices and why.**

- `peak_absmag_range` −20.6 to −17.5: after the peak brightnesses of SNe Ibn in
  {ref}`Hosseinzadeh et al. (2017) <ref-hosseinzadeh2017>`.
- Rate: 0.3% of core-collapse SNe, inside the 0.1–0.5% that ZTF's Bright Transient Survey suggests for SNe Ibn
  brighter than −17.5.
- Priors: our choices; no published sample of SN Ibn fits gives a population to draw from.

```{class-settings} SNIbn-CSM
```

(model-snicn-csm)=
## SNIcn-CSM

**What it is.** SNe Icn: ejecta hitting hydrogen- and helium-poor CSM, from redback's `csm_interaction` model.

**Choices and why.** Lower ejecta and CSM masses and faster ejecta than SNIbn-CSM (see the priors); ejecta
masses up to 3 solar masses, because {ref}`Pellegrino et al. (2022) <ref-pellegrino2022>` infer ≲ 2 for SNe Icn;
`peak_absmag_range` −20.2 to −17.0. Rate: about 0.05% of core-collapse SNe, from
{ref}`Perley et al. (2022) <ref-perley2022>`.

```{class-settings} SNIcn-CSM
```

(model-snib-csmshock)=
## SNIb-CSMShock

**What it is.** Stripped-envelope supernovae with an early first peak from the shock breaking out of nearby CSM,
followed by a radioactively powered peak ({ref}`Arnett 1982 <ref-arnett1982>`): redback's
`csm_shock_and_arnett`.

**Choices and why.** WV07 host dust, as the other stripped-envelope classes; `peak_absmag_range` −19.5 to −15.5;
rate 0.54% of core-collapse SNe: 3-9% of SNe Ibc show an early peak in ZTF ({ref}`Das et al. 2024 <ref-das2024>`).
It takes 10% of the Ib rate (5.4%) from SNIb+HostXT_V19 (rate group `SNIb`), which is 6% of the Ib + Ic rate
(9.15%), the middle of that range. Ejecta mass: a wide lognormal (median 2 solar masses), because Das et al.
found two groups, 6 of 14 below 1.5 and the rest above 2.4 solar masses; about 1/3 of the draws fall below
1.5 and 2/5 above 2.4.

**Limits.** The other priors (CSM mass and radius, nickel, opacities) are our choices.

```{class-settings} SNIb-CSMShock
```

(model-snia-csm)=
## SNIa-CSM

**What it is.** SNe Ia whose ejecta run into dense hydrogen-rich gas: a diluted SN Ia spectrum with SN IIn-like
emission on top ({ref}`Silverman et al. 2013 <ref-silverman2013>`). Each of the 400 templates (model kind
`ia_csm`, `elynx.models.ia_csm`) is the sum of a SALT3 SN Ia and one interaction template from the SNIIn-MOSFIT
library, scaled to a drawn peak and started near the SN Ia explosion.

**Choices and why.**

- **Why a sum of two models:** a single CSM model (redback `csm_nickel`) can't be bright, rise in 20 days *and*
  fade slowly: its power stops once the shock leaves the gas. Tried on about 1,000 settings, it faded about twice
  as fast as observed (PR #125).
- **Interaction part:** only slow, long MOSFiT IIn templates (34 of 839): r-band decline from peak to +100 days
  ≤ 1.2 mag and ≥ 150 days above 20% of peak. Peak M_B of this part uniform from −19.5 to −18.0, start 15–20 days
  before the SN Ia peak; our choices.
- **SN Ia part:** a normal SN Ia (x1 ~ N(0, 1), c ~ N(0, 0.1), M_B ~ N(−19.365, 0.15)); after SALT3 ends at
  +50 days it fades at 0.015 mag/day.
- **Tuning:** against the 12 ZTF SNe Ia-CSM of {ref}`Sharma et al. (2023) <ref-sharma2023>` (rest-frame r,
  median and 16–84%):

  | | Sharma et al. 2023 | SNIa-CSM |
  |---|---|---|
  | Peak M_r | −19.1 to −20.7, median −20.0 | −20.0 (−20.8 to −19.7) |
  | Explosion to peak | about 20 days | 20 days (19–39) |
  | Decline, peak to +100 days | 0.5–2.0 mag, median 1.07 | 1.27 mag (0.97–1.67) |
  | Time above 20% of peak | 130–458 days | 147 days (119–178) |

- **Rate:** 29 per Gpc³ per year (0.02–0.2% of SNe Ia; Sharma et al. 2023), on the SNIa-SALT3 redshift shape.
- **Hosts:** weighted by star formation (Sharma et al.: late-type hosts with recent star formation); WV07 host
  dust, as the SNIIn classes.

**Limits.** Objects stay bright for less time than the longest observed ones: the MOSFiT library has few longer
templates. Spectra stop at 1.1 micron (the MOSFiT range; see {ref}`sed-extension`). The narrow Hα line isn't a
separate component: it comes from the IIn templates' own spectra.

```{class-settings} SNIa-CSM
```

## Elsewhere: the other hydrogen-rich and stripped-envelope classes

The non-interacting Type II and IIb classes are on {doc}`hydrogen_rich`, and the non-interacting Ib, Ic and
Ic-BL classes on {doc}`stripped_envelope`.
