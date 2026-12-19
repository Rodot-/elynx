# Rare and exotic transients

Three ELAsTiCC2 classes with few observed examples, all from PLAsTiCC's MOSFiT libraries in SIMSED format
({ref}`Guillochon et al. 2018 <ref-guillochon2018>`; {ref}`Kessler et al. 2019 <ref-kessler2019>`). Their phase 0
is the start of the event, and all three use WV07 host dust, as in ELAsTiCC2. Two elynx classes split ELAsTiCC's
ILOT into its two best-studied kinds, luminous red novae ({ref}`model-lrn`) and intermediate-luminosity red
transients ({ref}`model-ilrt`); both share ILOT's classid (2244).

(model-ilot)=
## ILOT

**What it is.** Intermediate-luminosity optical transients: events between novae and supernovae in brightness,
such as stellar mergers and giant eruptions.

**Choices and why.** The rate (6% of the core-collapse rate, ELAsTiCC2's `DNDZ_ALLSCALE`) and `window_rest`
(−100 to +1,000 days, since some last years) are ELAsTiCC2's. Hosts weighted by star formation. With per-class
host models on, only the placement is set; the host choice stays as before.

```{class-settings} ILOT
```

(model-lrn)=
## LRN

**What it is.** Luminous red novae: the light of the gas thrown off when two stars merge (for example V1309 Sco,
V838 Mon, AT 2018bwo). A short, blue first peak is followed by a long, red plateau powered by hydrogen recombining
in the ejecta.

**Choices and why.**

- **Model (kind `lrn`, `elynx.models.lrn`):** the shell model of
  {ref}`Matsumoto & Metzger (2022) <ref-matsumoto2022>`. The ejecta (mass M_ej, mean velocity v_E, launch radius
  R0) are split into 60 velocity shells with their exponential profile, M(>v) ∝ exp(−(v/v_ej)³), between 0.1 and 3
  v_E. Each shell starts at R0 with internal energy equal to its kinetic energy. It then loses energy to expansion
  and to radiation leaking out over its diffusion time; its internal energy includes the recombination energy of
  hydrogen and helium (Saha equation). The opacity is theirs (electron scattering, H⁻, Kramers and a molecular
  floor; solar metallicity). The spectrum is a blackbody at the temperature set by the total luminosity and the
  radius of the brightest shell (their Eq. 19). Their Eq. (2) writes the expansion term with an effective γ; we
  use the plain first law, −P dV/dt, as their Appendix A does.
- **Check against the paper:** for M_ej = 1 M☉, v_E = 300 km/s, R0 = 10 R☉ the plateau lasts about 110 days at
  about 5 × 10³⁸ erg/s; their scaling formulas give 140–150 days at 5–6 × 10³⁸ erg/s.
- **Parameters:** log-uniform M_ej 0.03–100 M☉, v_E 200–1,500 km/s and R0 3–1,000 R☉; our choices, spanning the
  events in their Table 1. 400 templates with peak M_r between −16.5 and −10.5, built in about 6 minutes and
  cached.
- **Brightness spread:** templates are weighted so peak M_r follows the luminosity function measured by
  {ref}`Karambelkar et al. (2023) <ref-karambelkar2023>`, dN/dL ∝ L^−2.5, from M_r = −16 to −11
  (`luminosity_function` in the class file). Faint events are common, so the median simulated peak is about −11.5.
- **Result (80-template test, rest-frame r):** peak M_r −16.2 to −10.6; the light stays within 2.5 mag of peak
  for 74 days (12–308; ZTF LRNe last about 150 days); the plateau is 1.7 mag below the first peak; g − r is about
  0 at the first peak and 1.2 on the plateau (red, as observed).
- **Rate:** 7.8 × 10⁻⁵ per Mpc³ per year for −16 ≤ M_r ≤ −11 (Karambelkar et al. 2023), following star formation
  (`cc_s15` × 1.26). Hosts weighted by star formation; WV07 host dust.

**Limits.** Dust that forms in the ejecta after the plateau (which makes real LRNe fade in the optical and
brighten in the infrared) is not modelled, as in the paper. The first peak comes from the hot outer ejecta only;
the paper suggests a collision with gas lost before the merger can make it brighter and longer, which isn't
included. The plateau temperature is often 2,000–3,000 K, below the 3,000–4,000 K the paper quotes for observed
events.

```{class-settings} LRN
```

(model-ilrt)=
## ILRT

**What it is.** Intermediate-luminosity red transients, like SN 2008S and NGC 300 OT: faint, red explosions of
dust-enshrouded stars of about 8–15 M☉, possibly electron-capture supernovae. Peak M between about −11.5 and
−14.5, a rise of about two weeks, then a plateau or linear decline for 2–4 months and a tail that fades like
⁵⁶Co decay ({ref}`Cai et al. 2021 <ref-cai2021>`).

**Choices and why.**

- **Model:** redback `csm_nickel`: a weak explosion (kinetic energy 10⁴⁸–1.5 × 10⁴⁹ erg) into dense gas close to
  the star, plus 10⁻⁴–3 × 10⁻³ M☉ of ⁵⁶Ni (Cai et al. find 10⁻⁴ to 5 × 10⁻³ M☉) for the tail. The ranges are our
  choices, tuned in 14 rounds against Cai et al.
- **Result (150-template test, rest-frame r, median and 16–84%):**

  | | Cai et al. 2021 | ILRT |
  |---|---|---|
  | Peak M_r | −11.5 to −14.5 | −13.7 (−14.7 to −12.8) |
  | Explosion to peak | about 14 days (24 for AT 2018aes) | 29 days (23–48) |
  | Peak to half brightness | 20–50 days | 19 days (13–30) |
  | Fading, 150–300 days after peak | about 1 mag per 100 days (⁵⁶Co) | 1.06 (1.03–1.37) |
  | Colour | T 7,000–8,500 K at peak, about 5,000 K at 100 days | g − r 0.06 at peak, 0.71 at 100 days |

- **Brightness spread:** dN/dL ∝ L^−2.5 from M_r = −15.7 to −12 (Karambelkar et al. 2023, measured for
  M_r ≤ −13.5).
- **Rate:** 2 × 10⁻⁵ per Mpc³ per year for M_r ≤ −12: Karambelkar et al.'s extrapolation of their measured
  2.6 × 10⁻⁶ (M_r ≤ −13.5) with that luminosity function. It is about 20% of core-collapse SNe, as
  {ref}`Thompson et al. (2009) <ref-thompson2009>` found (`cc_s15` × 0.32). Hosts weighted by star formation;
  WV07 host dust.

**Limits.** In this model the rise and the fade are set by the same diffusion time, so objects rise a bit slower
and fade a bit faster than observed; no setting we tried fixed both. The infrared excess from pre-existing dust
isn't modelled.

```{class-settings} ILRT
```

(model-cart)=
## CART

**What it is.** Calcium-rich gap transients: faint, fast supernovae with strong calcium lines, often far from
their host's centre.

**Choices and why.** The rate (2.3 × 10⁻⁶ per year per Mpc³ with the Madau & Dickinson shape) and
`window_rest` are ELAsTiCC2's. Hosts weighted by stellar mass. With per-class host models on, only the placement is
set.

```{class-settings} CART
```

(model-pisn)=
## PISN

**What it is.** Pair-instability supernovae: very massive stars destroyed completely when their core becomes
unstable. Slow and bright.

**Choices and why.** The rate is ELAsTiCC2's: 0.33 times the {ref}`Pan, Loeb & Kasen (2012) <ref-pan2012>` curve, using
the same fifth-order fit as SNANA (`rate: {model: pisn_plk12, scale: 0.33}`). Before #92 elynx used the Madau &
Dickinson shape instead. With per-class host models on, SCOTCH's SLSN formula (small, star-forming
galaxies).

**Limits.** The fit turns negative above z = 6.6, so the rate is 0 there; PISNe that far away are too faint
for the surveys anyway.

```{class-settings} PISN
```

## Elsewhere: other slow, bright transients

Superluminous supernovae, which share PISN's host model, are on {doc}`luminous_fast` ({ref}`model-slsn-i`,
{ref}`model-slsn-i-magnetar`).
