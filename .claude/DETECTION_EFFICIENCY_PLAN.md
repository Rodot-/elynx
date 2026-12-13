# Detection efficiency and bogus detections (issue #38)

## Now
A point is a detection (PHOTFLAG 4096) when S/N >= `snr_detect` (5 for every survey;
`src/elynx/simulate.py`, `det = snr >= s.snr_detect`). The trigger needs 2 LSST detections at least 0.02 days
apart. No false (bogus) detections.

## Data (fetched, public)
`scripts/fetch_plasticc_searcheff.py` -> `$ELYNX_DATA_DIR/plasticc_searcheff/` (Zenodo 6672739, CC-BY-4.0):
- `LSST_SEARCHEFF_PIPELINE.DAT`: the curve PLAsTiCC and ELAsTiCC used, efficiency vs |S/N| per band, copied from
  DES (u = g, Y = z): 0 below S/N 3, 0.33 at S/N 5, about 0.5 at 5.6, 0.97 at 10, 1 at 15.
- `LSST_PIPELINE_LOGIC.DAT`: 2 detections in any band (as our trigger).
- `LSST_SPECEFF_DES+0.2mag.TEXT`, `LSST+4MOST_zHOST_{WFD,DDF}.TEXT`: spectroscopic and host-redshift
  efficiencies, for issue #37.

## Plan
1. A survey option `detection: {efficiency: <file or table>}`; without it, the hard S/N cut stays (TRAIN_01-03
   and every existing run file give exactly the same results).
2. With it, each point is a detection with probability eff(band, |S/N|). The random numbers come from their own
   seed sequence (run seed, class, object, survey), so turning it on changes nothing else in the object.
3. Store the probability per point (`SIM_DETECT_PROB`) so users can redo the selection.
4. Bogus detections (optional, separate): a rate per visit of false detections on points with no real flux
   change; flagged in a truth column.
5. Turn it on in `configs/runs/training.yaml` (TRAIN_04) for the surveys the user chooses; z_max and the pilot
   efficiency use the same rule.
6. Docs (simulation, surveys, configuration, limitations), CHANGELOG, tests; a trial: detections and trigger
   efficiency per class with and without.

## Open questions (in the PR)
See PR body.

## Decisions (Rodot-, PR #75, 2026-12-13)
1. LSST: PLAsTiCC curve. 2. DECam DES, PS1 Pantheon, Roman SNANA step (from SNDATA_ROOT, Zenodo 23934400); hard
cut for the rest; document it. 3. Positive S/N only. 4. Bogus later: issue #90. 5. On in the training run file.

## Done
- `src/elynx/detection.py` (reader, DetectionEfficiency, detection_rng); `SurveySetup.detection`; `observe(...,
  det_key)` (simulate: (batch seed, i); add-survey: (run seed, class, "addsurvey", SNID)); PHOT column
  `SIM_DETECT_PROB` (optional, like SIM_FLUXCALERR_UNCORR); `survey_overrides` in configs/runs/training.yaml.
- Follow-up surveys (JWST, Swift) can't have a detection section yet (observe raises); none needs one.
- Trial 2026-12-12 (training.yaml, 300 SNIa-SALT3 + 300 TDE, seed fixed): trigger eff SN Ia 0.231 both, TDE
  0.162 -> 0.167; LSST detected fraction by S/N 3-5/5-7/7-10/>10: 0/1/1/1 -> .18/.63/.92/.99. True fluxes identical;
  noisy fluxes of some objects differ (batch shares one rng; moved trigger shifts follow-up / spec-z draws). Not
  fixed: per-object streams would change TRAIN_01-03 seeded results. Note: `--set survey_overrides=null` does not
  clear the section (merge ignores null), and `--overwrite` keeps the old phot_columns list.
