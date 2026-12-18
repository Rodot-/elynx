# Superluminous and fast transients

Two groups powered, in these models, by a newborn magnetar (a fast-spinning, strongly magnetised neutron star)
that heats the ejecta. With a lot of ejecta the light is slow and very bright: Type I superluminous supernovae
(SLSNe-I). Hydrogen-rich superluminous supernovae (SLSNe II) are here too, powered mostly by the ejecta running
into dense circumstellar material (CSM), and in a few cases by a magnetar. With little ejecta it is fast and blue: fast blue optical transients (FBOTs), and their luminous,
AT2018cow-like cousins (LFBOTs).

**Shared choices.**

- **Hosts:** SLSNe-I favour small, star-forming, metal-poor galaxies; with per-class host models on, SCOTCH's
  SLSN formula (`preset: slsn`). FBOT and LFBOT hosts use the same formula as a stand-in. SLSN-II hosts use the
  core-collapse formula, as the SNIIn classes do.
- **The redback classes** compute 400 light curves each with redback's `basic_magnetar_powered` model
  ({ref}`redback <ref-sarin2024>`) from the priors in the file (spin period `p0`, magnetic field `bp`, ejecta
  mass and speed, opacities), and reject draws whose peak falls outside `peak_absmag_range`.

(model-slsn-i)=
## SLSN-I

**What it is.** The SLSN-I model of PLAsTiCC: the magnetar model of
{ref}`Nicholl et al. (2017) <ref-nicholl2017>` made with MOSFiT ({ref}`Guillochon et al. 2018 <ref-guillochon2018>`),
in SIMSED format. ELAsTiCC2 had two SLSN-I classes (with and without a host); elynx merges them into one.

**Choices and why.** WV07 host dust and the rate (2 × 10⁻⁸ per year per Mpc³ with the Madau & Dickinson shape)
from ELAsTiCC2. With per-class host models on, host dust is scaled with host mass (`dust_mass`). In TRAIN_03,
`rate_factors` halves SLSN-I and SLSN-I-Magnetar so that the pair shares one rate.

```{class-settings} SLSN-I
```

(model-slsn-i-magnetar)=
## SLSN-I-Magnetar

**What it is.** A model variant of SLSN-I computed with redback's magnetar model, with priors from the fits of
{ref}`Nicholl et al. (2017) <ref-nicholl2017>` to 38 SLSNe-I.

**Choices and why.**

- Spin period, magnetic field and ejecta mass: lognormals with Nicholl et al.'s medians and 1σ ranges: 2.4 ms
  (1.2–4), 0.8 × 10¹⁴ G (0.2–1.8), 4.8 solar masses (2.2–12.9). Their median kinetic energy (3.9 × 10⁵¹ erg)
  gives about 10,000 km/s, the median ejecta speed. Opacities and the temperature floor are our choices.
- `peak_absmag_range` −23 to −19.8: draws outside this are rejected (our choice).
- `uv_cutoff`: the flux below 3,000 Å is dimmed as (λ/3000 Å)^1, a stand-in for the strong ultraviolet line
  blanketing of SLSNe-I, as in Nicholl et al.'s absorbed blackbody; not energy-conserving.
- Rate: the full SLSN-I rate (the model-variant convention).

```{class-settings} SLSN-I-Magnetar
```

(model-slsn-ii-csm)=
## SLSN-II-CSM

**What it is.** Hydrogen-rich superluminous supernovae powered by interaction with several solar masses of CSM,
computed with redback's `csm_interaction` model. Not an ELAsTiCC class: class ID 2247, shared with
SLSN-II-Magnetar.

**Choices and why.**

- Priors (ejecta and CSM mass, ejecta speed, CSM density and radius, opacity) are our choices, tuned so the
  templates match the 107 ZTF SLSNe II of {ref}`Pessi et al. (2025) <ref-pessi2025>` in rest-frame r
  (timescales from peak to 1/e of the peak flux):

  | | elynx templates (median, 16–84%) | Pessi et al. 2025 |
  |---|---|---|
  | Peak M_r | −20.3 (−20.7 to −20.0) | −20.4 (−20.8 to −19.9) |
  | Brighter than −21 in r | 7% | 6% |
  | Decline | 84 d (46–168) | 89 d (60–172) |
  | Rise | 48 d (32–76) | 37 d (24–63) |

- `peak_absmag_range` −23 to −20 (M_B): the SNIIn classes stop at −20 and this class takes over. Pessi et al.
  select SLSNe II at −19.9 or brighter in any ZTF band.
- Opacity 0.2–0.34 cm²/g: electron scattering in hydrogen-rich gas. `uv_cutoff` as SNIbn-CSM (our choice).
- Rate: {ref}`Quimby et al. (2013) <ref-quimby2013>` measured 151 SLSNe II per Gpc³ per year at z = 0.15, which
  is 1.04 × 10⁻⁷ per Mpc³ per year at z = 0 on the Madau & Dickinson shape. The same conversion of their SLSN-I
  value gives 2.1 × 10⁻⁸, close to our SLSN-I rate from ELAsTiCC2 (2.0 × 10⁻⁸). This class takes 80%, since most SLSNe II show interaction.

**Limits.** Rises are about 10 days longer than observed: no prior set we tried brought them closer while
keeping the peaks and declines. Quimby et al.'s rate rests on few objects (+100%/−54%). Double peaks, seen in about 6.5% of the
real sample, are not modelled.

```{class-settings} SLSN-II-CSM
```

(model-slsn-ii-magnetar)=
## SLSN-II-Magnetar

**What it is.** SLSNe II powered by a magnetar, for the few without signs of interaction (SN 2008es-like),
computed with `basic_magnetar_powered`.

**Choices and why.** Slower spins (median 9 ms) and weaker fields (0.5 × 10¹⁴ G) than SLSN-I-Magnetar, so the
peaks are fainter; 7 solar masses of hydrogen-rich ejecta (opacity 0.2–0.34 cm²/g) at 7,000 km/s. All are our
choices, tuned to the same Pessi et al. sample: peak M_r −20.7 (−21.2 to −20.3), decline 74 days (46–129), rise
44 days (29–59). 20% of the SLSN-II rate.

**Limits.** Peaks are about 0.3 mag brighter and declines a little faster than the observed sample. The share
of magnetar-powered SLSNe II is not measured; 20% is our choice.

```{class-settings} SLSN-II-Magnetar
```

(model-fbot-magnetar)=
## FBOT-Magnetar

**What it is.** Fast blue optical transients as magnetar-powered explosions with low ejecta mass (median
0.3 solar masses) and fast ejecta. The closest ELAsTiCC2 class node is "Fast".

**Choices and why.** `peak_absmag_range` −20 to −15.75: rapidly evolving transients in DES peak between −15.75
and −22.25 ({ref}`Pursiainen et al. 2018 <ref-pursiainen2018>`), and LFBOT-Magnetar takes the part brighter
than −20. No `uv_cutoff`; host dust an exponential with $\tau$ = 0.2 (our choice: little dust; no population
study to use); rate 5.5% of core-collapse SNe, the middle of the 4-7% that
{ref}`Drout et al. (2014) <ref-drout2014>` found for rapidly evolving transients. Some of those are SNe IIb or Ibn
({ref}`Ho et al. 2023 <ref-ho2023>`), which elynx also simulates as their own classes.

**Limits.** A magnetar is one of several proposed power sources for FBOTs; the priors are our choices.

```{class-settings} FBOT-Magnetar
```

(model-lfbot-magnetar)=
## LFBOT-Magnetar

**What it is.** AT2018cow-like luminous FBOTs as magnetar-powered explosions with very low ejecta mass (median
0.15 solar masses) and very fast ejecta (median 35,000 km/s).

**Choices and why.** `peak_absmag_range` −22.5 to −19.8; hot temperature floor (10,000–20,000 K); rate 0.005% of
core-collapse SNe, inside ZTF's estimate (0.001–0.01%, 95% range). Priors and host dust ($\tau$ = 0.2) are our
choices.

**Limits.** As FBOT-Magnetar. Real LFBOTs also have strong X-ray and radio emission, which elynx does not model.

```{class-settings} LFBOT-Magnetar
```

## Elsewhere: pair-instability supernovae

Pair-instability supernovae are also very bright and slow, and share the SLSN host model; they are on
{doc}`rare` ({ref}`model-pisn`).
