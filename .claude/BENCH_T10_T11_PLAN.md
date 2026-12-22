# Benchmarks T10 (model transfer) and T11 (survey + model transfer): plan (issue #139)

## T10: model transfer
Leave one astrophysical model (or one family of models) out of a broad class in training; test on its objects.
Proxy for real transients, whose light curves match none of the simulation models exactly.

Broad classes with more than one model (benchmark class map, `groups`):

| Group | elynx models | ELAsTiCC models |
|---|---|---|
| SNIa | 9 (SALT2, SALT3, BayeSN, Hsiao, 91T-Nugent, SNEMO, Lensed, 03fg, CSM) | 1 |
| SNIa-91bg | 2 | 1 |
| SNIbc | 11 | 5 |
| SNII | 11 | 6 |
| Fast | 3 | 0 |
| KN | 3 | 2 |
| SLSN | 2 | 2, but one model (with/without host): not counted |
| SLSN-II | 2 | 0 |
| ILOT | 3 | 1 |

Model families (for family-out folds): V19 (`+HostXT_V19`), `-Templates`, Nugent, MOSFIT, redback (CSM, magnetar,
shock cooling, ...), SALT (SALT2+SALT3), single models otherwise.

Runs: within elynx; within ELAsTiCC (SNIbc, SNII, KN); cross (train on elynx without model m, test on ELAsTiCC's m).
Metrics: recall of the right broad class on the held-out model, against the same model when it is in training
(the "drop"); balanced accuracy on everything else (does leaving m out hurt other classes?); where the held-out
objects go instead.

## T11: survey + model transfer
2 x 2 design: surveys {real surveys in training, randomized surveys only} x models {all, model held out}; test on
held-out real surveys (T8's list) and on ELAsTiCC (LSST). Uses T8's survey-agnostic features (per-band features on
a wavelength grid) and its network variant. The cell "randomized only + model held out" is the estimate for real
transients seen by a real survey; the other cells separate the two effects and their interaction.

## Decisions (Rodot-, PR #140, 2026-12-20)
- Families as proposed for the first round, settable in the run file (e.g. 91T as their own). All three settings.
  One-model classes stay in training, never held out. Real-data test: #143. T11: own issue #142, built after T10.
  TRAIN_03_dev pilot, TRAIN_04 for the paper.

## Done (T10 trees)
- `benchmarks/model_transfer.py`, `elynx bench model-transfer`, `model_transfer:` in the run file; tests; docs.
- Next in this PR: pilot on TRAIN_03_dev (here, allowed period: LightGBM with 16 cores); GRU family-out variant.

## T11 build plan (issue #142, PR draft 2026-12-21)
- New `elynx bench survey-model-transfer` (report `T11`), module `benchmarks/survey_model_transfer.py`; reuses T8's
  `survey_features` (wavelength-grid features, same subsample) and T10's `family_of`/families.
- Broad classes only (as T10). For each seed, held-out real survey X (T8's list, skipped when a family has fewer
  than `min_test` test objects at X), and family F in a broad class with more than one family:
  b = real surveys except X, c = randomized only; with all models and without F. c fits don't depend on X, so they
  are shared across X (1 + n_families per seed); b fits are per X.
- Test: X's observations of F's test objects. recall(train set) = share put in the right broad class.
  T10 alone = recall(b, all) - recall(b, -F); T8 alone = recall(b, all) - recall(c, all);
  T11 total = recall(b, all) - recall(c, -F); interaction = total - T8 alone - T10 alone.
- TRAIN_03_dev counts: ATLAS/ZTF/SkyMapper/PS1 see 1-166 objects per family (0-33 in a 20% test split); JWST and
  Roman see almost all; DECam/BlackGEM/Euclid tens to ~100.

## T11 decisions (Rodot-, PR #161, 2026-12-22) and status
- Agreed: min_test 20 with skipped cells listed; ELAsTiCC test later (#164); trees first, network later (#163);
  broad classes only. Learning curves (from #148 part 2): #165.
- Built: `benchmarks/survey_model_transfer.py`, `elynx bench survey-model-transfer`, `survey_model_transfer:` in
  the run file; also `false_in_*` (other classes put in F's class) and a `seeds` column per cell.
- Pilot (TRAIN_03_dev, 3 seeds, 17 min here): run file `benchmarks/runfiles/train03dev_t11.yaml`, report in
  `benchmarks/train03dev/T11` on the NVMe drive. 29 cells; most of the weight is in Roman and JWST.
