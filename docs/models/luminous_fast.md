# Superluminous and fast transients

Two groups powered, in these models, by a newborn magnetar (a fast-spinning, strongly magnetised neutron star)
that heats the ejecta. With a lot of ejecta the light is slow and very bright: Type I superluminous supernovae
(SLSNe-I). With little ejecta it is fast and blue: fast blue optical transients (FBOTs), and their luminous,
AT2018cow-like cousins (LFBOTs).

**Shared choices.**

- **Hosts:** SLSNe-I favour small, star-forming, metal-poor galaxies; with per-class host models on, SCOTCH's
  SLSN formula (`preset: slsn`). FBOT and LFBOT hosts use the same formula as a stand-in.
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
