# Stripped-envelope supernovae

Core-collapse supernovae of massive stars that lost their hydrogen (Type Ib) or hydrogen and helium (Type Ic)
envelopes before exploding; Type Ic-BL have very fast ejecta and broad lines and are linked to long gamma-ray
bursts. All of these classes use observed templates: spectra of real supernovae over time.

**Shared choices.**

- **Three template sets:** the PLAsTiCC/ELAsTiCC2 templates (`-Templates`), the
  {ref}`Vincenzi et al. (2019) <ref-vincenzi2019>` set corrected for host dust (`+HostXT_V19`), and the Nugent
  and {ref}`Sako et al. (2011) <ref-sako2011>` templates as model variants. Each object uses one template.
- **Rates:** fractions (`scale`) of the {ref}`Strolger et al. (2015) <ref-strolger2015>` core-collapse rate,
  copied from ELAsTiCC2 for the ELAsTiCC2 classes. Each template set carries the full subtype rate (the ELAsTiCC2
  convention).
- **Hosts:** star-forming galaxies (`sfr`). With per-class host models on, SCOTCH's formula: star formation times
  (stellar mass)^0.36, no hosts below log sSFR −11.5, and for SNe Ic and Ic-BL a preference for metal-rich (Ic,
  12 + log O/H near 8.9) or metal-poor (Ic-BL, near 8.5) galaxies (see {doc}`../hosts`).

(model-snib-templates)=
## SNIb-Templates

**What it is.** The Type Ib templates of the PLAsTiCC NON1A set, as in ELAsTiCC2.

**Choices and why.** The per-template magnitude offsets and scatter (`non1a_offsets.by_index`), host dust (WV07)
and rate (5.4% of core-collapse SNe) are ELAsTiCC2's. With SNIb-CSMShock in the same run, it keeps 90% of the
rate (rate group `SNIb`; {doc}`../rates`).

**Limits.** A small number of templates (seven), so the variety of shapes is limited.

```{class-settings} SNIb-Templates
```

(model-snic-templates)=
## SNIc-Templates

**What it is.** The Type Ic templates of the PLAsTiCC NON1A set, as in ELAsTiCC2.

**Choices and why.** One offset and scatter for all templates (`default: [1.48, 1.10]`), WV07 host dust and the
rate (3.75% of core-collapse SNe), all from ELAsTiCC2.

```{class-settings} SNIc-Templates
```

(model-snib-hostxt-v19)=
## SNIb+HostXT_V19

**What it is.** The Type Ib templates of {ref}`Vincenzi et al. (2019) <ref-vincenzi2019>`, built from
well-observed supernovae and corrected for their hosts' dust, as in ELAsTiCC2.

**Choices and why.** Only the templates ELAsTiCC2 lists are used (`only_listed`), each with ELAsTiCC2's
offset, scatter and weight. No extra host dust, as in ELAsTiCC2 (the templates are dust-corrected, so this gives
dust-free objects; add `host_dust` to change that). With these settings the mean peak is M_B ≈ −17.6, matching
{ref}`Richardson et al. (2014) <ref-richardson2014>`.

```{class-settings} SNIb+HostXT_V19
```

(model-snic-hostxt-v19)=
## SNIc+HostXT_V19

**What it is.** The Type Ic templates of {ref}`Vincenzi et al. (2019) <ref-vincenzi2019>`, as in ELAsTiCC2.

**Choices and why.** As SNIb+HostXT_V19, with ELAsTiCC2's Ic template list; mean peak M_B ≈ −17.8.

```{class-settings} SNIc+HostXT_V19
```

(model-snicbl-hostxt-v19)=
## SNIcBL+HostXT_V19

**What it is.** The broad-lined Type Ic templates of {ref}`Vincenzi et al. (2019) <ref-vincenzi2019>`, as in
ELAsTiCC2.

**Choices and why.** As SNIb+HostXT_V19, with ELAsTiCC2's Ic-BL template list and rate (1.1% of core-collapse
SNe). With per-class host models on, hosts prefer low metallicity, as Ic-BL hosts do.

```{class-settings} SNIcBL+HostXT_V19
```

(model-snibc-nugent)=
## SNIbc-Nugent

**What it is.** The Nugent Ib/c template (sncosmo `nugent-sn1bc`; {ref}`Nugent et al. 2002 <ref-nugent2002>`), a
model variant of the Ib and Ic classes.

**Choices and why.** The template has no absolute scale, so its peak brightness is drawn from N(−17.5, 0.8),
close to the {ref}`Richardson et al. (2014) <ref-richardson2014>` luminosity function. WV07 host dust, as the
ELAsTiCC2 Ib/c classes. Rate: 9.15% of core-collapse SNe, the Ib and Ic rates together.

**Limits.** One template.

```{class-settings} SNIbc-Nugent
```

(model-snicbl-nugent)=
## SNIcBL-Nugent

**What it is.** The Nugent hypernova (broad-lined Ic) template (sncosmo `nugent-hyper`), a model variant of
SNIcBL+HostXT_V19.

**Choices and why.** Peak brightness N(−18.3, 0.6), close to the
{ref}`Richardson et al. (2014) <ref-richardson2014>` luminosity function; WV07 host dust; the Ic-BL rate
(1.1% of core-collapse SNe); low-metallicity hosts with per-class host models on.

**Limits.** One template.

```{class-settings} SNIcBL-Nugent
```

(model-snibc-p18)=
## SNIbc-P18

**What it is.** The 15 stripped-envelope templates of {ref}`Pierel et al. (2018) <ref-pierel2018>` (sncosmo
`snana-*`, version 2.0; 7 Ib and 8 Ic), one drawn per object. They are the SDSS, SNLS and CSP templates (including
the supernovae of SNIbc-s11) extended to 0.24-2.5 micron, with colours fitted to the best optical and
near-infrared photometry of each type. It replaces SNIbc-s11 (issue #124).

**Choices and why.** The same brightness, dust and rate as SNIbc-Nugent (and SNIbc-s11), so only the templates
differ. The templates end at +80 days; after that the flux fades at 0.02 mag/day, a typical stripped-envelope
late tail.

**Limits.** The near-infrared part is fitted to the average colours of the type. Past 2.5 micron the run's
`sed_extension` tail is used ({ref}`sed-extension`).

```{class-settings} SNIbc-P18
```

(model-snibc-s11)=
## SNIbc-s11

**Retired.** Replaced by {ref}`model-snibc-p18` (issue #124): it is no longer in `transients` or `all`, but a run file can
still name it, and datasets made with it can still be extended.

**What it is.** The four stripped-envelope templates of {ref}`Sako et al. (2011) <ref-sako2011>` from SDSS-II
(sncosmo `s11-2005hl`, `s11-2005hm`, `s11-2006jo` (Ib) and `s11-2006fo` (Ic)), one drawn per object. A model
variant added for issue #32.

**Choices and why.** The same brightness, dust and rate as SNIbc-Nugent, so only the templates differ. The
templates end at +80 days; after that the flux fades at 0.02 mag/day, a typical stripped-envelope late tail.

**Limits.** Four templates.

```{class-settings} SNIbc-s11
```

## Elsewhere: interacting and GRB-related classes

- **Stripped-envelope supernovae with CSM interaction** are described with the other interacting supernovae (on
  {doc}`interacting`): {ref}`model-snibn-csm` (helium-rich CSM), {ref}`model-snicn-csm` (hydrogen- and
  helium-poor CSM) and {ref}`model-snib-csmshock` (an early peak from shock breakout in nearby CSM).
- **Long gamma-ray bursts** come from Ic-BL supernovae; their afterglows are on {doc}`mergers_jets`
  ({ref}`model-grb-afterglow`).
