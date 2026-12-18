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

## Elsewhere: the other hydrogen-rich and stripped-envelope classes

The non-interacting Type II and IIb classes are on {doc}`hydrogen_rich`, and the non-interacting Ib, Ic and
Ic-BL classes on {doc}`stripped_envelope`.
