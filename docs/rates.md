# Rates, redshifts and class sizes

## Volumetric rates

Every class config has a `rate` block (events / yr / Mpc^3, comoving, rest-frame time).  The
functional forms follow the ELAsTiCC2 / SNANA `DNDZ` options and the values are taken from the
public ELAsTiCC2 READMEs (`DNDZ`, `DNDZ_ALLSCALE`):

| `model` | R(z) | Used by |
|---|---|---|
| `powerlaw` | `r0 (1+z)^alpha` | SNIa-91bg (3e-6, 1.5), kilonovae (3.2e-7, 0) |
| `powerlaw2` | piecewise `r0 (1+z)^alpha` on `[zmin, zmax)` | SN Ia: 2.5e-5 (1+z)^1.5 (z < 1), 9.7e-5 (1+z)^-0.5 |
| `md14` | `r0 (1+z)^2.7 / (1 + ((1+z)/2.9)^5.6)` ([Madau & Dickinson 2014](#ref-madau2014)) | SNIax 6e-6, SLSN-I 2e-8, CART 2.3e-6, PISN |
| `cc_s15` | `k h^2 A (1+z)^C / (((1+z)/B)^D + 1)` ([Strolger et al. 2015](#ref-strolger2015); A=0.015, B=1.5, C=5, D=6.1, k=0.0091, h=0.7) x `scale` | all core-collapse classes, ILOT (`scale` = ELAsTiCC `DNDZ_ALLSCALE`) |
| `tde` | `r0 10^(-5z/6)` | TDE (1e-6) |
| `pisn_plk12` | SNANA's fifth-order fit to the [Pan, Loeb & Kasen (2012)](#ref-pan2012) curve (`PISN_PLK12`), x `scale`; 0 above z = 6.6, where the fit turns negative | PISN (`scale` 0.33, as ELAsTiCC2) |
| `table` | interpolated from a two-column file `(z, R)` under `data/` | anything |

Optional keys: `scale` (multiplies R), `group` / `group_weight` (see below), and `lensing: {model: sis}`,
which multiplies R by the chance that a source at redshift z is multiply imaged by a galaxy (below).

**Lensing probability.**  `lensing: {model: sis}` multiplies the rate by the optical depth for multiple
imaging, tau(z) = (16 pi^3 / 30) n* (sigma*/c)^4 Gamma((4+alpha)/beta) / Gamma(alpha/beta) D_C(z)^3: isothermal
lens galaxies whose number per comoving volume does not change with time, in a flat universe ([Turner, Ostriker &
Gott 1984](#ref-turner1984)), with the SDSS early-type velocity dispersion function (n* = 8.0e-3 h^3 Mpc^-3,
sigma* = 161 km/s, alpha = 2.32, beta = 2.67; [Choi, Park & Vogeley 2007](#ref-choi2007)), as in [Oguri &
Marshall (2010)](#ref-oguri2010). It is 1.5e-4 at z = 1 and 5.6e-4 at z = 2. Lensed SNe that are magnified are
found more often, but that comes from the trigger, not from the rate. `SNIa-Lensed` uses it; before #92 it used
a flat 5e-4.

**Rates of the redback classes** (shares of the core-collapse rate). Two are subtypes of an ELAsTiCC2 class and
take their share out of its rate through a `group` (next paragraph), so they don't add objects to the sky:

| Class | Share of CC SNe | How | Source |
|---|---|---|---|
| SNIb-CSMShock | 0.54% | 10% of the Ib rate (5.4%), group `SNIb` with SNIb+HostXT_V19 (weights 0.1 / 0.9); that is 6% of Ib + Ic (9.15%) | 3-9% of SNe Ibc have an early peak ([Das et al. 2024](#ref-das2024)) |
| SNIIb-ShockCooling | 4.4% | 40% of the IIb rate (10.9%), group `SNIIb` with SNIIb+HostXT_V19 (weights 0.4 / 0.6) | 30.5-50% of SNe IIb have an early excess ([Ayala et al. 2025](#ref-ayala2025)) |
| FBOT-Magnetar | 5.5% | `scale: 0.055`, its own rate (no other class carries this population) | rapidly evolving transients are 4-7% of core-collapse SNe at z = 0.2 ([Drout et al. 2014](#ref-drout2014)); the middle |
| LFBOT-Magnetar | 0.00005 | 0.001-0.01% of core-collapse SNe ([Ho et al. 2023](#ref-ho2023)) |

**Model-variant groups.**  Classes that are alternative *models* of the same physical population
share its rate: members of a `group` split the rate in proportion to `group_weight` (default
equal).  `SNIa-SALT3`, `SNIa-SALT2`, `SNIa-BayeSN` and `SNIa-Hsiao` form the `SNIa-normal` group;
`SNIa-91bg` and `SNIa-91bg-Nugent` form `SNIa-91bg`.  Subtypes use the same mechanism with unequal
weights: `SNIb` (SNIb+HostXT_V19 0.9, SNIb-CSMShock 0.1) and `SNIIb` (SNIIb+HostXT_V19 0.6, SNIIb-ShockCooling
0.4). The split uses only the members in a run, so a run with just SNIIb+HostXT_V19 gives it the full IIb rate,
as in ELAsTiCC2.  Other variants (e.g. the Nugent
core-collapse templates) follow the ELAsTiCC2 convention that each model set carries the full
subtype rate.  A run can rescale a class's expected yield without touching its class config with
`class_sizes.rate_factors: {CLASS: factor}`; ELYNX_TRAIN_03 uses 0.5 for `SLSN-I` and `SLSN-I-Magnetar`
so that the pair shares one rate.

## Redshift distribution

`redshift.distribution` (CLI `--zdist`):

* **`rate`** (default): z is drawn from `dN/dz ∝ R(z)/(1+z) dV_c/dz` on `[z_min, z_max]`, where
  `z_max` is the class's detectability limit.  Detection efficiency is *not* put in by hand: the
  trigger applies it, so the accepted objects follow the realistic **observed** redshift
  distribution.
* **`uniform`**: flat in z (TRAIN_01 behaviour).
* **`rate_weighted_uniform`**: generated flat in z, with `SIM_RATE_WEIGHT = p_rate(z)/p_uniform(z)`
  in HEAD (weights average to 1), so one dataset serves both uses.

`SIM_RATE_WEIGHT` is written in every mode (1 for `rate`; 1 if a class has no rate).  A class
can override the mode with `redshift: {distribution: uniform}` in its own config.

## Class sizes

`class_sizes.mode` (default `rate`):

* **`rate`**: `n_total` (default 200,000) objects are split over the classes in proportion to the
  *expected observed* yield `N_obs = eps x ∫ R(z)/(1+z) dV/dz dz x f_sky`.  The trigger efficiency
  `eps` is measured with a pilot run of `pilot_n` (3,000) objects per class, cached in
  `data/derived/pilot_cache.json`.  Every class gets at least `min_per_class` (100) and at most
  `max_per_class` (unset).
* **`fixed`**: `n_per_class` objects for every class (`--n N`).
* **Per class**: `class_sizes.per_class: {SNIa-SALT3: 5000}` or `--n-class SNIa-SALT3=5000`
  (repeatable) fixes individual classes; the others follow the mode (in `rate` mode the fixed
  classes are taken out of `n_total` first).

`elynx yields -c RUN.yaml` prints the rate integral, efficiency, expected observed number per
year in the simulated sky band and the resulting class sizes, without writing a dataset.  The
values used by a run are stored in each model's README (`expected_yield`) and in
`A_DATASET.json` (`runs[].class_sizes`).
