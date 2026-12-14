# Rare and exotic transients

Three ELAsTiCC2 classes with few observed examples, all from PLAsTiCC's MOSFiT libraries in SIMSED format
({ref}`Guillochon et al. 2018 <ref-guillochon2018>`; {ref}`Kessler et al. 2019 <ref-kessler2019>`). Their phase 0
is the start of the event, and all three use WV07 host dust, as in ELAsTiCC2.

(model-ilot)=
## ILOT

**What it is.** Intermediate-luminosity optical transients: events between novae and supernovae in brightness,
such as stellar mergers and giant eruptions.

**Choices and why.** The rate (6% of the core-collapse rate, ELAsTiCC2's `DNDZ_ALLSCALE`) and `window_rest`
(−100 to +1,000 days, since some last years) are ELAsTiCC2's. Hosts weighted by star formation. With per-class
host models on, only the placement is set; the host choice stays as before.

```{class-settings} ILOT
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
