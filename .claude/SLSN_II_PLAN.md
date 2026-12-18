# SLSN-II models (issue #121)

## Sources
- Pessi et al. 2025 (A&A 695, A142): 107 ZTF SLSNe II. Median peak about -20.3 mag (optical); rise from about
  two weeks to over three months; decline from about 20 days to over a year; no correlation between peak and
  timescales; redder and slower than SLSNe I. CSM interaction is the favoured power source.
- Quimby et al. 2013 (MNRAS 431, 912): SLSN-II rate 151 (+151 -82) Gpc^-3 yr^-1 at z ~ 0.15; SLSN-I 32 at
  z = 0.17 (our SLSN-I r0 = 2e-8 Mpc^-3 yr^-1 on the md14 shape matches that).
- redback models: csm_interaction (mej, csm_mass, vej, eta, rho, kappa, r0) as for SNIbn/SNIcn-CSM;
  basic_magnetar_powered as for SLSN-I-Magnetar.

## Plan
1. SLSN-II-CSM (gentype 141): redback csm_interaction, heavy CSM (several solar masses), peak range and
   timescales checked against Pessi et al. 2025 (peak, rise, decline distributions).
2. SLSN-II-Magnetar (gentype 142, optional, see questions): magnetar with H-rich ejecta (SN 2008es-like,
   no narrow lines), lower UV cut than SLSN-I.
3. Rate: md14 shape, r0 from Quimby et al. 2013 (151 Gpc^-3 yr^-1 at z ~ 0.15 -> about 1.1e-7 Mpc^-3 yr^-1 at
   z = 0), shared between the variants with rate_factors.
4. Hosts, dust, window, docs/models page section, CHANGELOG, class list, tests (template build, peak range).
5. Check: peak magnitude, rise and decline distributions of a small run against Pessi et al. 2025.

## Answers (Rodot-, PR #122, 2026-12-18)
1. Cap the SNIIn classes at -20 (option b); TRAIN_03_dev may differ. 2. Both models. 3. Unique classid -> 2247.
4. Core-collapse host formula.

## Done
- `peak_absmag_max` (factory.build_library): brighter objects drawn again; classes without it unchanged.
  SNIIn-MOSFIT / -Nugent / +HostXT_V19 capped at -20 (0.4% / 6.5% / 16.6% removed), rates lowered by the same share.
- SLSN-II-CSM (141) and SLSN-II-Magnetar (142), classid 2247, md14 r0 8.3e-8 / 2.1e-8.
  Tuning (scratch script, rest-frame sdss r, 1/e timescales, 200 templates):
  CSM peak M_r -20.3 [-20.7,-20.0], 7% < -21, decline 84 d [46,168], rise 48 d [32,76];
  magnetar -20.7 [-21.2,-20.3], decline 74 d [46,129], rise 44 d [29,59];
  Pessi r: -20.4 [-20.8,-19.9], 6% < -21, decline 89 [60,172], rise 37 [24,63].
  Rise stays ~10 d long for every CSM prior set tried (17 sets).
- broad map: SLSN = [2242, 2247]; benchmark class map: separate SLSN-II group; SELDON map: SLSN.
- Docs (luminous_fast, interacting, classes, index, references), CHANGELOG, tests/test_slsn_ii.py.
