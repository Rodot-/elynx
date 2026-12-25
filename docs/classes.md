# Transient classes

This page lists the classes and their numbers. Each model, every setting chosen for it and why, its options and
its limits are described in {doc}`models/index`.

Class definitions live in `configs/classes/<NAME>.yaml`.  Names, `gentype` (SIM_TYPE_INDEX) and
`classid` follow the ELAsTiCC2 training sample.  Population settings (SIMSED parameter
distributions, NON1A magnitude offsets, host-extinction laws, rest-frame time windows) were
taken from the public ELAsTiCC2 README files (`data/derived/elasticc2_readmes`).

| Class | GENTYPE | classId | Model | Source |
|---|---|---|---|---|
| SNIa-SALT3 | 10 | 2222 | SALT3-NIR (sncosmo), SK16 x1/c, alpha=0.14, beta=3.1, sigma_int=0.1 | sncosmo |
| SNIa-91bg | 11 | 2226 | SIMSED 91bg (stretch, color weights) | PLAsTiCC |
| SNIax | 12 | 2225 | SIMSED Iax; host A_V (tau 1.7, half-Gauss 0.6) | PLAsTiCC |
| SNIb-Templates | 20 | 2223 | NON1A SNIbc templates (Ib), per-template MAGOFF | PLAsTiCC |
| SNIb+HostXT_V19 | 21 | 2223 | V19 templates (Ib) | SNDATA_ROOT |
| SNIc-Templates | 25 | 2223 | NON1A SNIbc templates (Ic) | PLAsTiCC |
| SNIc+HostXT_V19 | 26 | 2223 | V19 templates (Ic) | SNDATA_ROOT |
| SNIcBL+HostXT_V19 | 27 | 2223 | V19 templates (Ic-BL) | SNDATA_ROOT |
| SNII-NMF | 30 | 2224 | SIMSED NMF (pc1-3 weights) | PLAsTiCC |
| SNII-Templates | 31 | 2224 | NON1A SNII templates (IIP) | PLAsTiCC |
| SNII+HostXT_V19 | 32 | 2224 | V19 templates (IIP/IIL) | SNDATA_ROOT |
| SNIIn-MOSFIT | 35 | 2224 | SIMSED MOSFiT IIn | PLAsTiCC |
| SNIIn+HostXT_V19 | 36 | 2224 | V19 templates (IIn) | SNDATA_ROOT |
| SNIIb+HostXT_V19 | 37 | 2224 | V19 templates (IIb) | SNDATA_ROOT |
| SLSN-I | 40 | 2242 | SIMSED MOSFiT SLSN-I (ELAsTiCC's +host and no_host merged) | PLAsTiCC |
| TDE | 42 | 2243 | SIMSED MOSFiT TDE; host A_V exp(0.4) | PLAsTiCC |
| ILOT | 45 | 2244 | SIMSED MOSFiT ILOT | PLAsTiCC |
| CART | 46 | 2245 | SIMSED MOSFiT CART | PLAsTiCC |
| KN_K17 | 50 | 2232 | SIMSED [Kasen et al. 2017](#ref-kasen2017) | PLAsTiCC |
| KN_B19 | 51 | 2232 | POSSIS grid ([Bulla 2019](#ref-bulla2019); [Dhawan et al. 2020](#ref-dhawan2020)), isotropic viewing angles | POSSIS (Google Drive), converted |
| PISN | 59 | 2246 | SIMSED MOSFiT PISN | PLAsTiCC |

Classes using SIMSED libraries with `GENAV_WV07` in ELAsTiCC get host extinction from the
[Wood-Vasey et al. (2007)](#ref-wood-vasey2007)-like distribution (approximation: exponential tau=0.334 plus a
half-Gaussian core).

**KN_B19** uses the public POSSIS 2019 grid (200 models x 11 viewing angles, uniform in
cos(theta)), converted to SIMSED format with `scripts/convert_possis.py`.  ELAsTiCC2 used a
related BNS 2-component grid that is not public.  The POSSIS grid ends 15 days after merger; later
times decline at 0.3 mag/day.

## Model-variant classes (not in ELAsTiCC2)

Alternative models of populations already covered, for model-systematics studies.  GENTYPEs are
100+ and `classid` is the closest ELAsTiCC2 taxonomy node.

| Class | GENTYPE | classId | Model | Luminosity / population |
|---|---|---|---|---|
| SNIa-SALT2 | 110 | 2222 | SALT2 (`salt2`, K21 retraining; sncosmo) | as SNIa-SALT3 |
| SNIa-BayeSN | 111 | 2222 | BayeSN M20 (LightCurveLynx `BayesnModel`) | theta ~ N(0,1), A_V ~ Exp(0.252), R_V = 2.9, M_B = -19.6 +- 0.1 |
| SNIa-Hsiao | 112 | 2222 | [Hsiao et al. 2007](#ref-hsiao2007) template (sncosmo `hsiao`) | M_B ~ N(-19.6, 0.15), A_V ~ Exp(0.329), R_V = 2.9 |
| SNIa-91T-Nugent | 113 | 2222 | Nugent `nugent-sn91t` | M_B ~ N(-19.6, 0.2); rate 9% of SN Ia |
| SNIa-91bg-Nugent | 114 | 2226 | Nugent `nugent-sn91bg` | M_B ~ N(-17.4, 0.4) |
| SNIa-SNEMO | 115 | 2222 | SNEMO7 ([Saunders et al. 2018](#ref-saunders2018); sncosmo `snemo7`), each object with the published shape coefficients of one of 171 SNfactory supernovae | M_B ~ N(-19.365, 0.1), A_V ~ Exp(0.329), R_V = 2.9; SNEMO covers 3305-8586 A, SALT3-NIR is joined on outside (`extend: none` for optical only) |
| SNIbc-Nugent | 120 | 2223 | Nugent `nugent-sn1bc` | M_B ~ N(-17.5, 0.8), WV07 host dust |
| SNIcBL-Nugent | 121 | 2223 | Nugent `nugent-hyper` | M_B ~ N(-18.3, 0.6) |
| SNIbc-P18 | 126 | 2223 | [Pierel et al. 2018](#ref-pierel2018) templates to 2.5 micron (7 Ib, 8 Ic; sncosmo `snana-*` 2.0) | as SNIbc-Nugent; 0.02 mag/day after +80 d |
| SNIbc-s11 | 125 | 2223 | Retired (replaced by SNIbc-P18): [Sako et al. 2011](#ref-sako2011) SDSS templates (three Ib, one Ic; sncosmo `s11-*`) | as SNIbc-Nugent; 0.02 mag/day after +80 d |
| SNIIP-Nugent | 130 | 2224 | Nugent `nugent-sn2p` | M_B ~ N(-16.75, 0.9) |
| SNIIL-Nugent | 131 | 2224 | Nugent `nugent-sn2l` | M_B ~ N(-17.6, 0.8) |
| SNIIn-Nugent | 132 | 2224 | Nugent `nugent-sn2n` | M_B ~ N(-18.5, 1.0) |
| SNII-P18 | 135 | 2224 | [Pierel et al. 2018](#ref-pierel2018) templates to 2.5 micron (24 II-P; sncosmo `snana-*` 2.0) | as SNIIP-Nugent; Co-56 decline after +80 d |
| SNII-s11 | 134 | 2224 | Retired (replaced by SNII-P18): [Sako et al. 2011](#ref-sako2011) SDSS templates (three II-P, one II-L/P; sncosmo `s11-*`) | as SNIIP-Nugent; Co-56 decline after +80 d |
| SNIa-Lensed | 150 | 2222 | SALT3 + strong lensing (unresolved images) | see below |
| SNIa-03fg | 116 | 2222 | SALT3-NIR, x1 0 to 3, brighter peak ({ref}`model-snia-03fg`) | median M_B ≈ −20.0; rate 0.12% of SN Ia |
| SNIa-CSM | 117 | 2222 | SALT3 SN Ia + MOSFiT SN IIn interaction template (kind `ia_csm`, {ref}`model-snia-csm`) | peak M_B −21 to −19.1; 29 per Gpc³ per year |
| KN-GW | 180 | 2232 | KN_B19 POSSIS grid, kept by GW detection (`gw_detection`, {ref}`model-kn-gw`) | 98 BNS mergers per Gpc³ per year |
| LRN | 190 | 2244 | Matsumoto & Metzger (2022) stellar-merger shell model (kind `lrn`, {ref}`model-lrn`) | peak M_r −16 to −11, dN/dL ∝ L^−2.5; 7.8 × 10⁴ per Gpc³ per year |
| ILRT | 191 | 2244 | redback `csm_nickel`, faint and slow ({ref}`model-ilrt`) | peak M_r −15.7 to −12; 2 × 10⁴ per Gpc³ per year |

The luminosity functions follow [Richardson et al. (2014)](#ref-richardson2014)-like values (configurable via
`normalize`).  BayeSN's amplitude is calibrated numerically against the model's own rest-frame
B-band peak; the BayeSN and Hsiao means are set to the median brightness of the SALT3 population
(-19.365 - alpha<x1> + beta<c>).  elynx evaluates BayeSN's Hsiao-template spline with a cached,
vectorised (numerically identical) version of the LightCurveLynx code (~70x faster).
BayeSN is only evaluated inside `model.phase_range` (default -10 to +40 rest-frame days, the M20
W-spline knots).  LightCurveLynx's own range (-20 to +85 d) extrapolates the W spline, which
diverges in the blue (fluxes > 1e40 nJy below ~3500 A after +60 d) and made distant BayeSN objects
spuriously detectable; outside the range the class `time_extrapolation` (0.3 mag/day rise before
-10 d, 0.025 mag/day decline after +40 d) is used instead.
BayeSN's flux is 0 outside 1000-25000 A in the rest frame, the wavelength range of its Hsiao template. Beyond
that the template spline diverges (over 1e20 nJy at 30000 A), and the host dust law (F99) fails below 1000 A.
Only the far wings of very wide bands reach there, such as some made-up bands; values inside the range are
unchanged (existing BayeSN data rebuild exactly).

**Lensed SNe Ia.**  `lensing:` in a class config multiplies the light curve into `lens_nimg`
images (70% doubles, 30% quads) with magnifications `lens_mu1..4` (total log-normal, median 5.1,
0.25 dex, >= 2) and delays `lens_dt1..4` (doubles: log-normal median 39 d, 0.4 dex; quads:
U(0, dt_max), dt_max median 8 d).  Images are unresolved, so the observed flux is
`sum_k mu_k F(t - dt_k)`.  All values are recorded as `SIM_lens_*`.  Lensing can be switched on
for any class.

(checks-peak)=
The peak absolute magnitudes produced by these settings agree with the luminosity functions they
were tuned to, e.g. V19 classes (mean M_B): IIn -18.7, IIb -17.1, Ib -17.6, Ic -17.8
([Richardson et al. 2014](#ref-richardson2014)); SNIa-91bg -17.3; KN_B19 M_R -16.6 to -13.7.

## redback classes (from ELYNX_TRAIN_03)

`kind: redback` computes `n_templates` SEDs with a redback model (`model.redback_model`) from the
`model.priors`, at 10 pc in the rest frame (cached in `data/derived/sedcache`; seeded). Draws outside
`peak_absmag_range` (peak M_B) are rejected. `uv_cutoff` dims the flux below a cutoff wavelength as
`(wave/cutoff)^index` (line blanketing; not energy-conserving). Each prior's source, or "our
choice", is written next to it in the class file; all can be edited. Each object uses one of the 400 templates.

| Class | GENTYPE | classId | redback model | Rate (approximate) | UV cutoff |
|---|---|---|---|---|---|
| SNIbn-CSM | 122 | 2223 | csm_interaction | 0.3% of CC SNe | yes |
| SNIcn-CSM | 123 | 2223 | csm_interaction | 0.05% of CC SNe | yes |
| SNIb-CSMShock | 124 | 2223 | csm_shock_and_arnett | 0.54% of CC SNe (from the Ib rate) | yes |
| SNIIb-ShockCooling | 133 | 2224 | shockcooling_morag_and_arnett | 4.4% of CC SNe (from the IIb rate) | yes |
| SLSN-I-Magnetar | 140 | 2242 | basic_magnetar_powered | full SLSN-I rate (halved with SLSN-I in TRAIN_03 via `rate_factors`) | yes |
| SLSN-II-CSM | 141 | 2247 | csm_interaction | 80% of the SLSN-II rate (8.3e-8 x MD14) | yes |
| SLSN-II-Magnetar | 142 | 2247 | basic_magnetar_powered | 20% of the SLSN-II rate (2.1e-8 x MD14) | yes |
| FBOT-Magnetar | 160 | 2230 | basic_magnetar_powered | 5.5% of CC SNe | no |
| LFBOT-Magnetar | 161 | 2230 | basic_magnetar_powered | 0.005% of CC SNe | no |
| GRB-Afterglow | 170 | 2230 | tophat (afterglowpy), viewing angle < 0.4 rad | 2e-8 x MD14 | no |

## Adding a class

Create `configs/classes/MyClass.yaml`, with the reason for each setting as a comment next to it, and add the
class's subsection to the right page of {doc}`models/index` (the tests check that every class has one):

```yaml
name: MyClass
gentype: 99
classid: 2200
category: transient            # or e.g. "variable" (not selected by `classes: transients`)
retired: false                 # true: replaced by another class; only used when a run file names it
host_weighting: sfr            # mass | sfr | mass+sfr | none
window_rest: [-50, 300]        # rest-frame days around t0 to simulate
model:
  kind: simsed                 # salt3 | salt2 | simsed | non1a | sncosmo_templates | bayesn | redback
  path: sed_models/<library>   # relative to data/
  weights: {PARAM: {mean: 0.0, sigma: 1.0, range: [-2, 2]}}   # optional SIMSED weights
  normalize: {mean: -17.0, sigma: 1.0}   # optional: rescale to a peak-M_B Gaussian
  peak_absmag_max: -20.0                 # optional: objects with a brighter peak M_B are drawn again
host_dust: {tau: 0.3, rv: 3.1}           # optional host extinction
time_extrapolation: {after_mag_per_day: 0.025}   # before_mag_per_day: 0 (= zero flux before the model)
rate: {model: cc_s15, scale: 0.05}       # volumetric rate (see Rates); group: ... to share
lensing: {enabled: false}                # optional strong lensing
```

`kind: sncosmo_templates` takes `sources: [name, ...]` (any sncosmo `TimeSeriesSource`, e.g. the
SNANA, s11 or v19 template sets) and draws one per object; `normalize` sets the luminosity
function because these templates have arbitrary amplitudes.

`peak_absmag_max` (any template kind: `simsed`, `non1a`, `sncosmo_templates`, `redback`) draws again every
object whose peak rest-frame M_B, after `normalize`, offsets and scatter, is brighter than the limit. Objects
already fainter are unchanged. The SNIIn classes use −20, where the SLSN-II classes start ({doc}`models/luminous_fast`).
Class ID 2247 (SLSN-II) is not an ELAsTiCC class; to compare with ELAsTiCC labels, map it to 2242 (SLSN).

Still to come: non-transient classes, including microlensing
([#33](https://github.com/Rodot-/elynx/issues/33)).  New model *kinds* (e.g. PyLIMA or LCLIB light-curve
libraries for non-transient classes) are added by registering a builder in
`elynx/models/factory.py`.
