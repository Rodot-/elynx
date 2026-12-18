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
