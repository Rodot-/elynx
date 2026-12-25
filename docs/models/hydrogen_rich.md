# Hydrogen-rich supernovae

Core-collapse supernovae of massive stars that kept their hydrogen envelope: Type II-P (a long plateau), II-L
(a linear decline) and IIb (hydrogen at first, then helium). They are the most common supernovae by volume.
Type IIn, whose light comes from collision with surrounding gas, are on {doc}`interacting`.

**Shared choices.**

- **Rates:** fractions of the {ref}`Strolger et al. (2015) <ref-strolger2015>` core-collapse rate, from
  ELAsTiCC2 for the ELAsTiCC2 classes (for example 16.2% for SNII-NMF and SNII-Templates, 32.5% for
  SNII+HostXT_V19). Each model set carries the full subtype rate, as in ELAsTiCC2.
- **Hosts:** star-forming galaxies (`sfr`). With per-class host models on, SCOTCH's formula for SNe II: star
  formation times (stellar mass)^0.16, no hosts below log sSFR −11.5 (see {doc}`../hosts`).
- **Late times:** many templates end before the light fades. SNe II then fade at the cobalt-56 decay rate.

(model-snii-nmf)=
## SNII-NMF

**What it is.** The SN II model of PLAsTiCC ({ref}`Kessler et al. 2019 <ref-kessler2019>`) built with
non-negative matrix factorisation (NMF), in SNANA's SIMSED format. Each object uses one grid point, chosen by the
weights on its three parameters (`pc1`–`pc3`).

**Choices and why.** The component weights and the rate (16.2% of core-collapse SNe) are ELAsTiCC2's.

```{class-settings} SNII-NMF
```

(model-snii-templates)=
## SNII-Templates

**What it is.** The Type II-P templates of the PLAsTiCC NON1A set, as in ELAsTiCC2.

**Choices and why.** One offset and scatter for all templates (`default: [1.50, 1.05]`) and the rate (16.2%),
from ELAsTiCC2.

```{class-settings} SNII-Templates
```

(model-snii-hostxt-v19)=
## SNII+HostXT_V19

**What it is.** The Type II-P and II-L templates of {ref}`Vincenzi et al. (2019) <ref-vincenzi2019>`, corrected
for their hosts' dust, as in ELAsTiCC2.

**Choices and why.** ELAsTiCC2's template list, offsets, scatter, weights and rate (32.5%). No extra host dust,
as in ELAsTiCC2.

```{class-settings} SNII+HostXT_V19
```

(model-sniib-hostxt-v19)=
## SNIIb+HostXT_V19

**What it is.** The Type IIb templates of {ref}`Vincenzi et al. (2019) <ref-vincenzi2019>`, as in ELAsTiCC2.

**Choices and why.** ELAsTiCC2's template list and rate (10.9%), shared with SNIIb-ShockCooling when both are in
a run (this class keeps 60%; {doc}`../rates`); no extra host dust. Mean peak M_B ≈ −17.1,
matching {ref}`Richardson et al. (2014) <ref-richardson2014>`.

```{class-settings} SNIIb+HostXT_V19
```

(model-sniip-nugent)=
## SNIIP-Nugent

**What it is.** The Nugent II-P template (sncosmo `nugent-sn2p`; {ref}`Nugent et al. 2002 <ref-nugent2002>`), a
model variant.

**Choices and why.** Peak brightness N(−16.75, 0.9), close to the {ref}`Richardson et al. (2014)
<ref-richardson2014>` luminosity function; WV07 host dust; rate 25% of core-collapse SNe. `window_rest` reaches
+450 days to cover the plateau and the tail.

**Limits.** One template.

```{class-settings} SNIIP-Nugent
```

(model-sniil-nugent)=
## SNIIL-Nugent

**What it is.** The Nugent II-L template (sncosmo `nugent-sn2l`), a model variant.

**Choices and why.** Peak brightness N(−17.6, 0.8), close to the Richardson et al. (2014) luminosity function;
WV07 host dust; rate 7.5% of core-collapse SNe.

**Limits.** One template.

```{class-settings} SNIIL-Nugent
```

(model-snii-p18)=
## SNII-P18

**What it is.** The 24 Type II-P templates of {ref}`Pierel et al. (2018) <ref-pierel2018>` (sncosmo `snana-*`,
version 2.0), one drawn per object. They are the SDSS, SNLS and CSP templates (the same supernovae as SNII-s11 and
SNII-Templates) extended to 0.24-2.5 micron, with colours fitted to the best optical and near-infrared photometry
of each type; they were made for JWST and Roman simulations. It replaces SNII-s11 (issue #124).

**Choices and why.** The same brightness, dust and rate as SNIIP-Nugent (and SNII-s11), so only the templates
differ. The one peculiar template (`snana-2007ms`, II-pec) is left out. The templates end at +80 days; after that
the flux fades at the cobalt-56 rate (0.0098 mag/day).

**Limits.** The near-infrared part is fitted to the average colours of the type, not measured for each supernova;
the fade after +80 days skips the drop at the end of the plateau. Past 2.5 micron the run's `sed_extension` tail
is used ({ref}`sed-extension`).

```{class-settings} SNII-P18
```

(model-snii-s11)=
## SNII-s11

**Retired.** Replaced by {ref}`model-snii-p18` (issue #124): it is no longer in `transients` or `all`, but a run file can
still name it, and datasets made with it can still be extended.

**What it is.** The four Type II templates of {ref}`Sako et al. (2011) <ref-sako2011>` from SDSS-II (II-P:
sncosmo `s11-2005lc`, `s11-2005gi`, `s11-2006jl`; II-L/P: `s11-2004hx`), one drawn per object. A model
variant added for issue #32.

**Choices and why.** The same brightness, dust and rate as SNIIP-Nugent, so only the templates differ. The
templates end at +80 days (+60 for 2006jl); after that the flux fades at the cobalt-56 rate (0.0098 mag/day).

**Limits.** Four templates; the fade after +80 days skips the drop at the end of the plateau.

```{class-settings} SNII-s11
```

(model-sniib-shockcooling)=
## SNIIb-ShockCooling

**What it is.** Double-peaked SNe IIb: a first peak from the cooling of the shocked envelope
({ref}`Morag et al. 2023 <ref-morag2023>`) followed by a radioactively powered peak
({ref}`Arnett 1982 <ref-arnett1982>`), computed with {ref}`redback <ref-sarin2024>`
(`shockcooling_morag_and_arnett`). 400 light curves are made from the priors and each object uses one.

**Choices and why.**

- `priors`: our choices for the envelope and ejecta (shock speed, envelope mass, ejecta mass, nickel fraction,
  radius, opacities); see the file.
- `peak_absmag_range` −19 to −15: draws outside this are rejected. SNe IIb with and without an early excess
  have similar peaks ({ref}`Ayala et al. 2025 <ref-ayala2025>`), so the range brackets the SNIIb+HostXT_V19
  peaks (mean $M_B$ −17.1, {ref}`Richardson et al. 2014 <ref-richardson2014>`).
- `uv_cutoff`: the flux below 3,000 Å is dimmed as (λ/3000 Å)^1, a stand-in for line blanketing (the same cut as
  SLSN-I-Magnetar, from {ref}`Nicholl et al. 2017 <ref-nicholl2017>`; our choice here). It does not conserve energy.
- Rate: 4.4% of core-collapse SNe: 40% of the SN IIb rate (10.9%), the middle of the 30.5-50% of SNe IIb that
  show an early excess in ATLAS ({ref}`Ayala et al. 2025 <ref-ayala2025>`). It is taken out of SNIIb+HostXT_V19's
  rate (rate group `SNIIb`), so the two together have the IIb rate.

**Limits.** The priors were not fitted to observed SNe IIb.

```{class-settings} SNIIb-ShockCooling
```

## Elsewhere: Type IIn

SNe IIn are hydrogen-rich too, but their light comes from the collision with circumstellar material, so they are
described with the other interacting supernovae: {ref}`model-sniin-mosfit`, {ref}`model-sniin-hostxt-v19` and
{ref}`model-sniin-nugent` (on {doc}`interacting`).
