# Kilonovae and gamma-ray burst afterglows

Transients from neutron-star mergers and from relativistic jets: kilonovae (the glow of radioactive heavy
elements made in a merger) and gamma-ray burst (GRB) afterglows (a jet hitting the surrounding gas).

(model-kn-k17)=
## KN_K17

**What it is.** The kilonova models of {ref}`Kasen et al. (2017) <ref-kasen2017>`, in the SIMSED format of
PLAsTiCC, as in ELAsTiCC2.

**Choices and why.** WV07 host dust and the rate (3.2 × 10⁻⁷ per year per Mpc³, flat in redshift) from
ELAsTiCC2. Hosts weighted by stellar mass. With per-class host models on, kilonovae are never placed in the inner
20% of their host's light (`light_fraction: [0.2, 1.0]`), because the merging stars were kicked away from where
they formed (as in SCOTCH, {ref}`Lokken et al. 2023 <ref-lokken2023>`).

```{class-settings} KN_K17
```

(model-kn-b19)=
## KN_B19

**What it is.** The POSSIS kilonova grid of {ref}`Bulla (2019) <ref-bulla2019>` and
{ref}`Dhawan et al. (2020) <ref-dhawan2020>`: 200 models (ejecta mass 0.01–0.1 solar masses, angle φ
15–75°, temperature 3,000–9,000 K), each seen from 11 viewing angles spaced evenly in cos θ, so viewing angles are
random. Converted to SIMSED format with `scripts/convert_possis.py`.

**Choices and why.**

- ELAsTiCC2 used a related grid (`BULLA-BNS-M2-2COMP`) that is not public, so elynx uses the public 2019 grid
  instead.
- The grid ends 15 days after the merger; later, the flux fades at 0.3 mag/day (kilonovae fade at about
  0.3–0.5 mag/day).
- Host dust, rate, hosts and placement as KN_K17. Peak magnitudes run from M_R ≈ −16.6 to −13.7.

**Limits.** Nothing after 15 days except the fixed fade.

```{class-settings} KN_B19
```

(model-grb-afterglow)=
## GRB-Afterglow

**What it is.** Afterglows of long gamma-ray bursts seen on-axis or slightly off-axis: a top-hat jet computed
with afterglowpy ({ref}`Ryan et al. 2020 <ref-ryan2020>`) through redback's `tophat` model. 400 light curves are
made from the priors and each object uses one. The closest ELAsTiCC2 class node is "Fast".

**Choices and why.**

- Viewing angle up to 0.4 radians (`thv`): on-axis and slightly off-axis jets only.
- Magnetic-field fraction $\epsilon_B$: log-normal, median 10^−4.5, from about 10⁻⁸ to 10⁻², after
  {ref}`Santana et al. (2014) <ref-santana2014>` (range 10⁻⁸–10⁻³, median a few × 10⁻⁵).
- Energy, jet width, density and the other shock parameters: our choices; see the file.
- Host dust: an exponential with $\tau$ = 0.2 and $A_V$ ≤ 2 (our choice).
- `peak_absmag_range` −32 to −12: wide on purpose, so almost no draw is rejected.
- `n_phases` 140 and `n_waves` 40: more time steps and fewer wavelengths than the defaults (120 and 160). The
  time grid is spaced logarithmically from 0.005 days, so the first hours are covered.
- Rate: about 1 per Gpc³ per year for jets pointing at us, divided by 0.0038 for a 5° jet and multiplied by
  0.079 for viewing angles below 0.4 radians, giving 2 × 10⁻⁸ per year per Mpc³ with the Madau & Dickinson shape.
- After the last computed phase the flux fades at 0.05 mag/day.
- Hosts: with per-class host models on, the SCOTCH formula for Ic-BL (long GRBs come from Ic-BL supernovae), with
  low metallicity.

**Limits.** No supernova underneath the afterglow; no reverse shock; most priors are our choices.

```{class-settings} GRB-Afterglow
```

## Elsewhere: the supernovae under long GRBs

Long gamma-ray bursts come from broad-lined Type Ic supernovae, which are on {doc}`stripped_envelope`
({ref}`model-snicbl-hostxt-v19`, {ref}`model-snicbl-nugent`).
