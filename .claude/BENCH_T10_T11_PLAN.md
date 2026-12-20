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
