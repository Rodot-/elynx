# Shared choices

Settings that many classes use, explained once. Each class's subsection only says which of these it uses and
with what values.

## What a class file contains

| Setting | What it does | Default |
|---|---|---|
| `gentype`, `classid` | the class's number (SNANA `SIM_TYPE_INDEX`) and its node in the ELAsTiCC2 taxonomy | required |
| `category` | `transient` classes are chosen by `classes: transients` in a run file | `transient` |
| `host_weighting` | the simple host choice: `mass`, `sfr`, `mass+sfr` or `none` (see {ref}`models-hosts`) | `mass` |
| `window_rest` | rest-frame days around the model's phase 0 that are simulated | required |
| `model` | which model makes the light, and its population settings (`kind` picks the model type) | required |
| `host_dust` | dust in the host galaxy (see {ref}`models-dust`) | none |
| `time_extrapolation` | how the light fades outside the model's time range (see {ref}`models-time`) | fade at 0.025 mag/day |
| `rate` | how often the class happens per volume, against redshift (see {ref}`models-rates`) | none |
| `host_model` | the detailed per-class host model, used only with `hosts.class_models: true` | off |
| `lensing` | strong gravitational lensing into several images | off |

## Model types (`model.kind`)

| `kind` | What it is | Classes |
|---|---|---|
| `salt3`, `salt2` | the SALT spectral model of SNe Ia, with stretch `x1` and colour `c` ({ref}`Kenworthy et al. 2021 <ref-kenworthy2021>`, {ref}`Guy et al. 2007 <ref-guy2007>`) | SNIa-SALT3, SNIa-SALT2, SNIa-Lensed |
| `bayesn` | the BayeSN hierarchical SN Ia model ({ref}`Mandel et al. 2022 <ref-mandel2022>`) | SNIa-BayeSN |
| `snemo` | the SNEMO SN Ia model ({ref}`Saunders et al. 2018 <ref-saunders2018>`) | SNIa-SNEMO |
| `simsed` | a grid of spectra over time and model parameters in SNANA's SIMSED format (mostly from PLAsTiCC, {ref}`Kessler et al. 2019 <ref-kessler2019>`); each object uses one grid point | 91bg, Iax, NMF, MOSFiT classes, kilonovae |
| `non1a` | a set of observed-template spectra in SNANA's NON1ASED format; each object uses one template, with that template's magnitude offset and scatter | the `-Templates` and `+HostXT_V19` classes |
| `sncosmo_templates` | any sncosmo spectral time series; one is drawn per object and scaled to a luminosity function | Hsiao, Nugent and Sako classes |
| `redback` | light curves computed with {ref}`redback <ref-sarin2024>` from physical parameters drawn from `priors` | the CSM, shock-cooling, magnetar and GRB classes |

The `non1a` settings come straight from ELAsTiCC2: `non1a_offsets` gives, per template number, the magnitude
offset (MAGOFF), the Gaussian scatter (MAGSMEAR) and, for the V19 sets, a weight (WGT). `default` applies to
templates not listed; `only_listed: true` uses only the templates listed.

(models-luminosity)=
## Brightness

- **SALT-based SNe Ia** use the Tripp relation: peak $M_B = -19.365 - \alpha x_1 + \beta c$ plus a Gaussian
  intrinsic scatter `sigma_int`, with `alpha` = 0.14 and `beta` = 3.1 as in ELAsTiCC2. `x1` and `c` follow the
  asymmetric Gaussians of {ref}`Scolnic & Kessler (2016) <ref-scolnic2016>` (G10 model, high-redshift sample).
- **Templates with no absolute scale** (`sncosmo_templates`) take `normalize: {mean, sigma}`: each object's peak
  rest-frame B-band magnitude is drawn from that Gaussian. For core-collapse classes the means and widths are close
  to the luminosity functions of {ref}`Richardson et al. (2014) <ref-richardson2014>`. For SN Ia variants the
  mean is the median brightness of the SALT3 population before dust, so the variants match SNIa-SALT3.
- **SIMSED and redback classes** keep the brightness the model gives. `redback` classes reject parameter draws
  whose peak falls outside `peak_absmag_range`, which keeps the population inside the observed range for that
  type.
- **Check:** the peak magnitudes these settings produce agree with the luminosity functions they were tuned to
  (examples on {doc}`../classes`).

(models-dust)=
## Host dust

`host_dust` draws the host-galaxy extinction $A_V$ for each object from SNANA's distribution

$$P(A_V) \propto e^{-A_V/\tau} + \mathrm{ratio}\; e^{-A_V^2 / 2\sigma^2}$$

between `av_min` (0) and `av_max` (3), and applies the {ref}`Cardelli, Clayton & Mathis (1989)
<ref-cardelli1989>` law (CCM89) in the rest frame with $R_V$ = `rv`.

- **`wv07: true`** uses the {ref}`Wood-Vasey et al. (2007) <ref-wood-vasey2007>`-like values SNANA calls
  `GENAV_WV07` ($\tau$ = 0.334, $\sigma$ = 0.1, ratio = 3). ELAsTiCC2 used it for most SIMSED and template
  classes, so elynx does too. It is an approximation of the published distribution.
- **`tau`** (an exponential): used where ELAsTiCC2 gave one (TDE; SN Iax, with its own Gaussian core). For our
  own classes: $\tau$ = 0.329 with $R_V$ = 2.9 and $A_V$ ≤ 2 for the template SN Ia variants, the population
  of the BayeSN M20 model ({ref}`Mandel et al. 2022 <ref-mandel2022>`), and $\tau$ = 0.2 with $A_V$ ≤ 2 for FBOT-Magnetar,
  LFBOT-Magnetar and GRB-Afterglow (our choice: little dust; no population study to use). SNIbn-CSM and
  SNIcn-CSM use WV07, as the other core-collapse classes.
- **One $R_V$ per object (option):** `rv: {mean, sigma}` instead of a number draws each object's $R_V$ from a
  normal distribution, kept between 2 and 6 (the range of the CCM89 law; `min` and `max` can narrow it), and
  stores it as `SIM_host_rv`. For SNe Ia, the {ref}`Thorp & Mandel (2022) <ref-thorp2022>` population is
  `{mean: 2.59, sigma: 0.62}`; the template SN Ia class files carry it as a commented option. The cut at 2 removes
  the lowest 17% of that population, because CCM89 is not defined below 2.
- **No `host_dust`:** the V19 templates were already corrected for their hosts' dust, and ELAsTiCC2 added none.
  BayeSN draws its own dust inside the model (`tau_Av`, `Rv`).
- **Milky Way dust** is added to every object: $E(B-V)$ from the {ref}`Schlegel et al. (1998)
  <ref-schlegel1998>` map times 0.86 ({ref}`Schlafly & Finkbeiner 2011 <ref-schlafly2011>`), with the
  {ref}`Fitzpatrick (1999) <ref-fitzpatrick1999>` law and $R_V$ = 3.1 (see {doc}`../simulation`).

(models-time)=
## Time window and fading

- **`window_rest`** is the range of rest-frame days around phase 0 that is simulated (stretched by 1 + z, and
  widened so the survey sees the run-up and fade). ELAsTiCC2 classes copy ELAsTiCC2's `GENRANGE_TREST`. Phase 0
  is the B-band peak for SALT and BayeSN, and the start of the model (explosion or merger) for MOSFiT, SIMSED and
  redback models; for some sncosmo templates it is the start of the template, as noted in each class.
- **`time_extrapolation`**: many models stop before the light has faded. Past the model's last phase the flux
  fades at `after_mag_per_day` (default 0.025 mag/day, the late-time rate ELAsTiCC uses); before its first phase
  it is zero unless `before_mag_per_day` is set (then it rises at that rate). Classes override this where the
  physics differs: 0.3 mag/day for kilonovae, the cobalt-56 rate (0.0098) for SNe II, 0.02 for stripped-envelope
  templates, 0.05 for GRB afterglows.

(models-rates)=
## Rates and redshifts

Each class's `rate` block gives how many happen per year per comoving Mpc³ against redshift. The values of the
ELAsTiCC2 classes are copied from the ELAsTiCC2 READMEs (`DNDZ`, `DNDZ_ALLSCALE`); core-collapse classes are a
fraction (`scale`) of the {ref}`Strolger et al. (2015) <ref-strolger2015>` core-collapse rate. Model variants of
the same kind of object share one rate through `group`. Rates set both each object's redshift and how many
objects each class gets. Full details: {doc}`../rates`.

(models-hosts)=
## Host galaxies

Each object gets a host galaxy from the COSMOS2020 catalogue ({ref}`Weaver et al. 2022 <ref-weaver2022>`).

- **Simple choice** (`host_weighting`, the default): hosts are weighted by stellar mass (`mass`), star-formation
  rate (`sfr`) or both. Old-population transients (SNe Ia, kilonovae, TDEs) lean on mass; transients from massive
  stars lean on star formation.
- **Per-class host model** (`host_model`, with `hosts.class_models: true` in a run file): each class follows the
  SCOTCH formulas ({ref}`Lokken et al. 2023 <ref-lokken2023>`) for which galaxy hosts it and where in the galaxy
  it sits, plus elynx's own additions (the TDE green-valley weighting, the SN Ia mass step). Every key, its
  reference and a trial are on {doc}`../hosts`.

## Distances

Every object's brightness also depends on its distance. Two effects can be switched on for a whole run (both are
on in the ELYNX_FULL_01 run file):

- **peculiar velocities** (`peculiar_velocity: {sigma: 300}` km/s) shift the observed redshift and the distance
  ({ref}`Davis et al. 2011 <ref-davis2011>`);
- **weak lensing** (`weak_lensing: {map: PLANCKCOSMO}`) brightens or dims each object by a draw from SNANA's
  lensing magnification maps.

Details: {doc}`../simulation`.
