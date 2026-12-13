# Tidal disruption events

(model-tde)=
## TDE

**What it is.** A star torn apart by a galaxy's central black hole; the debris falling back makes a bright, blue
flare lasting months. The model is PLAsTiCC's TDE library, made with MOSFiT's TDE model
({ref}`Mockler et al. 2019 <ref-mockler2019>`; {ref}`Guillochon et al. 2018 <ref-guillochon2018>`), in SIMSED
format, as in ELAsTiCC2.

**Choices and why.**

- `window_rest` −100 to +500 days around phase 0 (the disruption), from ELAsTiCC2.
- Host dust: an exponential with $\tau$ = 0.4, from ELAsTiCC2.
- Rate: $10^{-6}\,10^{-5z/6}$ per year per Mpc³, ELAsTiCC2's TDE rate; its fall with redshift follows
  {ref}`Kochanek (2016) <ref-kochanek2016>`.
- Hosts: weighted by stellar mass (`mass`) by default; the per-class host model below refines this.
- **Per-class host model** (with `hosts.class_models: true`):
  - **Green-valley galaxies:** TDEs are found mostly in galaxies between star-forming and passive
    ({ref}`Hammerstein et al. 2021 <ref-hammerstein2021>`, {ref}`Law-Smith et al. 2017 <ref-lawsmith2017>`).
    The weight is stellar mass times a Gaussian in log sSFR centred on −11.0 with width 0.5, so the peak sits in
    the middle of the green valley (log sSFR about −11.5 to −10.5) and one width reaches both edges. On COSMOS2020
    at z < 0.6 this puts 68% of the TDE host weight in the green valley, against 25% with mass alone
    (issue #68).
  - **Placement:** in the inner 30% of the galaxy's light (`light_fraction: [0, 0.3]`), since TDEs happen at the
    centre.
  - **Post-starburst hosts:** many TDE hosts are post-starburst galaxies. The `psb_boost` option can favour them,
    but it is off: COSMOS2020 has too few such galaxies with good measurements (see {doc}`../hosts`).
  - SCOTCH's own TDE formula is not used (it is still available as `preset: tde`); {doc}`../hosts` explains why.

**Limits.** The SIMSED library is a fixed grid of model parameters; TDEs unlike any grid point are not
included.

```{class-settings} TDE
```
