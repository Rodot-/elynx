# Plan: more models (issue #32)

Status: plan only (2026-12-12), waiting for the user's answers in the PR.

## What sncosmo offers (checked 2026-12-12, sncosmo registry)
- s11 (Sako et al. 2011): 8 TimeSeriesSource templates (4 II, 3 Ib, 1 Ic). Works with the existing
  `sncosmo_templates` builder: a class file listing the sources is enough.
- v19 (Vincenzi et al. 2019): 132 sources (66 templates, raw and host-extinction corrected). These are the same
  templates our four `+HostXT_V19` classes already read from SNANA's files, so adding them would duplicate.
- SNEMO (snemo2 / snemo7 / snemo15, Saunders et al. 2018) and SUGAR (Leget et al. 2020): SN Ia models with free
  parameters; each needs a distribution per parameter, best taken from the published fits to their training samples.
- Not in the issue: salt3-nir (SALT3 extended to 2 micron, Pierel et al. 2022): useful for Roman, Euclid and JWST.

## Steps (proposal; one PR each)
1. sncosmo variants: s11 (one class per type, or added to the existing template classes), SNEMO and SUGAR SN Ia
   variant classes, optionally salt3-nir. Small downloads through sncosmo into $ELYNX_DATA_DIR/cache/sncosmo.
2. Infrared flag: today a band is dropped when the model covers less than `min_cov` of it at the object's redshift.
   Option: keep such bands with the SED extended (e.g. a blackbody / Rayleigh-Jeans tail matched at the model's edge)
   and flag those points in PHOT. Off by default; existing datasets unchanged.
3. Literature classes: SNe Ia-CSM, 03fg-like (super-Chandra) SNe Ia, luminous red novae, ILRTs, SLSNe II, kilonovae
   with the viewing angle tied to a gravitational-wave detection. Each needs a model source (templates, redback,
   or a parametric model) and a rate.
4. Wrappers: MOSFiT (LightCurveLynx wrapper) to make models on the fly; microlensing (PyLIMA, BAGLE,
   VBMicrolensing). New packages, conda-forge where possible; Galactic microlensing also needs a Galactic stellar
   population for positions and rates.

## Decisions (user, PR #72, 2026-12-12)
1. Order as proposed; do all of them. 2. The skippable one may be skipped. 3. New classes (not variants of
existing ones). 4. Draw parameters from published fits. 5. salt3-nir: use it where it covers the bands; otherwise
splice templates to the union of wavelengths, or use the IR model only for IR bands when the optical model does not
reach there. 6. OK, considering 5 where possible. 7. OK.

## Progress
- Step 1 done: SNII-s11 (gentype 134) and SNIbc-s11 (125) from the 8 Sako+2011 templates (s11 ends at +80 d;
  Co-56 / 0.02 mag/day tails). SNIa-SNEMO (115), kind `snemo`: published c1..c6 of 171 SNfactory SNe
  (snfactory.lbl.gov/snemo AllCoeffs table, md5 cebb3effb8089d51df52fd6b8d15d8ff, in $ELYNX_DATA_DIR/snemo).
  The table has no A_s, so As = 0 and colour comes from host dust. 100-object trial: detection 11.8% (SALT3 12.5%).
- SUGAR: VizieR J/A+A/636/A46 not reachable on 2026-12-12 (CDS FTP "page unavailable", VizieR closed the
  connection); retry later, one request.
- User 2026-12-12 (PR #72 comment): finish this PR without SUGAR; SUGAR is issue #77 (user downloads the VizieR
  files by hand; drawing from published distributions is an optional alternative there).
- User 2026-12-12 (PR #72): SNEMO colour via host dust OK (q8). q9: join SNEMO to salt3-nir, keep an optical-only
  option -> `SNEMONIRSource` (src/elynx/models/snemo_nir.py), `model.extend: salt3-nir` (default) or `none`.
  Inside 3305-8586 A identical to SNEMO; outside SALT3-NIR (x1=0, c=0) scaled per phase to the mean over the 100 A
  next to each edge. Red edge meets within a few %, blue edge up to ~50% at some phases (fast UV changes). Peak
  B-J (AB) = -1.74. Trial: all bands of all surveys get data; detection 12.5% (SALT3 12.5%).
- Step 2 (2026-12-18, branch ir-extension): run option `sed_extension` (elynx/models/sed_extension.py):
  RedPowerLawTail (f_nu ~ lambda^-index, default 2, anchored to the mean of the last 11 points = 100 A, clipped
  >= 0) set as the model's `_wave_extrap_after`; `spec.wave_range` widened to max_wavelength (default inf),
  `spec.model_wave_range` keeps the model's own; PHOT `SIM_SEDEXT` = band transmission share past the red edge.
  Compatibility key (fingerprint), z_max and pilot cache keys unchanged when off. Trial (rubin+ztf+roman+euclid,
  LSST trigger, 100 each of SNIa-SALT3 / SNII-s11 / TDE, seed 11): off == master (HEAD and PHOT equal); on: SALT3
  unchanged (edge 2 micron), s11 +396 points (Roman F158/F184, Euclid H), TDE +5992 (Roman F129-F184, Euclid J/H);
  add-survey PS1 verify error 0; add-survey with a run file without the option refused.

  Answers on #123 (2026-12-18): keep the lambda^-2 tail; on in training.yaml; no max_wavelength (far-IR models:
  issue #124); no PHOTFLAG bit.

- Step 3a (2026-12-18/19, branch literature-classes, PR #125): user said yes to all suggestions (SALT3 for 03fg;
  LRN own model and ILRT new class in a second PR; KN-GW skips the trigger with a follow-up schedule; two PRs).
  - SNIa-CSM: redback csm_nickel tried on ~1,000 settings, fades ~2x too fast (decline 2.1 vs 1.07 mag/100 d);
    user chose option 2: kind ia_csm (src/elynx/models/ia_csm.py) = SALT3 SN Ia + MOSFiT IIn template (34 of 839
    pass decline <= 1.2, duration >= 150 d). vs Sharma 2023: M_r -20.0, rise 20 d, decline 1.27, duration 147 d.
  - SNIa-03fg: SALT3, x1 U(0,3), MB -19.7, sigma 0.4; rate 0.12% of Ia (Desai 2026 ASAS-SN). NIR excess not modelled.
  - KN-GW (gentype 180): elynx.gw (Finn & Chernoff SNR, single equivalent detector, range 280 Mpc O5, SNR 8),
    z to the horizon; survey rubin_too (Andreoni 2024 gold sequence, fraction 0.33, per-epoch filters/exptime).
    60-object trial: mean |cos i| 0.79, SNR 8-46, 30% followed up and all detected.
  - Silicon/sulfur SNe (21yfj): issue #126. After this and the LRN/ILRT PR: run review-everything (user).
- Step 3b (2026-12-19, branch lrn-ilrt): LRN = new kind lrn (src/elynx/models/lrn.py), Matsumoto & Metzger 2022
  per-shell model (Saha H/He EOS table, -P dV/dt + diffusion leak, Eq. 7 opacity, blackbody at Eq. 19 T_eff).
  Check: M=1, v=300, R0=10 -> plateau ~110 d at ~5e38 (paper scalings 140-150 d, 5-6e38). Plateau T 2000-3000 K
  (paper quotes 3000-4000 K for observed events; not tuned). Priors log-U mej 0.03-100, vej 200-1500, r0 3-1000.
  ILRT = redback csm_nickel, 14 tuning rounds (scratch ilrt/i1..i14); rise vs fade trade-off can't be fixed.
  Both: luminosity_function weighting (L^-2.5, Karambelkar 2023); rates 7.8e-5 (LRN) and 2e-5 (ILRT, extrapolated).

- Step 4 (2026-12-19, branch wrappers-step4, plan only): LightCurveLynx 0.8.5 has MOSFiTWrapperModel,
  PyLIMAWrapperModel, BagleWrapperModel and the Microlensing effect (VBMicrolensing), but none of mosfit, pyLIMA,
  BAGLE or VBMicrolensing is on conda-forge (checked with mamba search). PyPI has mosfit 1.3, pylima 1.9.8 and
  vbmicrolensing 5.7; BAGLE is not on PyPI. Microlensing overlaps issue #33 (non-transient classes). Questions
  asked in the draft PR #131; no code until answered.
  User 2026-12-19 (PR #131): yes to all three suggestions: conda-forge only (no pip installs); skip MOSFiT
  (redback and the PLAsTiCC MOSFiT grids cover its models); microlensing moves to issue #33 with the other
  non-transient classes. Step 4 is closed with no code; #32 is done apart from SUGAR (#77) and far-IR models (#124).
