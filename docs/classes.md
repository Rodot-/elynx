# Transient classes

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
| KN_K17 | 50 | 2232 | SIMSED Kasen et al. 2017 | PLAsTiCC |
| KN_B19 | 51 | 2232 | POSSIS grid (Bulla 2019; Dhawan et al. 2019), isotropic viewing angles | POSSIS (Google Drive), converted |
| PISN | 59 | 2246 | SIMSED MOSFiT PISN | PLAsTiCC |

Classes using SIMSED libraries with `GENAV_WV07` in ELAsTiCC get host extinction from the
Wood-Vasey et al. (2007)-like distribution (approximation: exponential tau=0.334 plus a
half-Gaussian core).

**KN_B19** uses the public POSSIS 2019 grid (200 models x 11 viewing angles, uniform in
cos(theta)), converted to SIMSED format with `scripts/convert_possis.py`.  ELAsTiCC2 used a
related BNS 2-component grid that is not public.  The POSSIS grid ends 15 days after merger; later
times decline at 0.3 mag/day.

The peak absolute magnitudes produced by these settings agree with the luminosity functions they
were tuned to, e.g. V19 classes (mean M_B): IIn -18.7, IIb -17.1, Ib -17.6, Ic -17.8
(Richardson et al. 2014); SNIa-91bg -17.3; KN_B19 M_R -16.6 to -13.7.

## Adding a class

Create `configs/classes/MyClass.yaml`:

```yaml
name: MyClass
gentype: 99
classid: 2200
category: transient            # or e.g. "variable" (not selected by `classes: transients`)
host_weighting: sfr            # mass | sfr | mass+sfr | none
window_rest: [-50, 300]        # rest-frame days around t0 to simulate
model:
  kind: simsed                 # salt3 | simsed | non1a
  path: sed_models/<library>   # relative to data/
  weights: {PARAM: {mean: 0.0, sigma: 1.0, range: [-2, 2]}}   # optional SIMSED weights
  normalize: {mean: -17.0, sigma: 1.0}   # optional: rescale to a peak-M_B Gaussian
host_dust: {tau: 0.3, rv: 3.1}           # optional host extinction
time_extrapolation: {after_mag_per_day: 0.025}
```

New model *kinds* (e.g. LightCurveLynx wrappers for redback, PyLIMA or LCLIB light-curve
libraries for non-transient classes) are added by registering a builder in
`elynx/models/factory.py`.
