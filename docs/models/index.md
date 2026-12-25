# Models

This section describes every class elynx simulates: which model makes its light, where the model comes from,
every setting we chose and **why**, what you can change, and where the model stops being trustworthy.

- **One page per family** of classes (below), with one subsection per class.
- **Each subsection ends with a settings table** read straight from the class's file in `configs/classes/` when
  these pages are built, so the table always matches the file. Its last column is the comment written next to
  that setting in the file. Reasons for a choice live in two places: next to the setting in the file (short) and
  on these pages (longer, with references).
- **Settings shared by many classes** (luminosity, dust, time windows, rates, host galaxies, distances) are
  explained once, on {doc}`shared`.

```{toctree}
:maxdepth: 1

shared
sn_ia
stripped_envelope
hydrogen_rich
interacting
luminous_fast
tde
mergers_jets
rare
```

## Which page has which class

| Family | Classes |
|---|---|
| {doc}`sn_ia` | SNIa-SALT3, SNIa-SALT2, SNIa-BayeSN, SNIa-Hsiao, SNIa-SNEMO, SNIa-91T-Nugent, SNIa-03fg, SNIa-91bg, SNIa-91bg-Nugent, SNIax, SNIa-Lensed |
| {doc}`stripped_envelope` | SNIb-Templates, SNIc-Templates, SNIb+HostXT_V19, SNIc+HostXT_V19, SNIcBL+HostXT_V19, SNIbc-Nugent, SNIcBL-Nugent, SNIbc-P18, SNIbc-s11 (retired) |
| {doc}`hydrogen_rich` | SNII-NMF, SNII-Templates, SNII+HostXT_V19, SNIIb+HostXT_V19, SNIIP-Nugent, SNIIL-Nugent, SNII-P18, SNII-s11 (retired), SNIIb-ShockCooling |
| {doc}`interacting` | SNIIn-MOSFIT, SNIIn+HostXT_V19, SNIIn-Nugent, SNIbn-CSM, SNIcn-CSM, SNIb-CSMShock, SNIa-CSM |
| {doc}`luminous_fast` | SLSN-I, SLSN-I-Magnetar, SLSN-II-CSM, SLSN-II-Magnetar, FBOT-Magnetar, LFBOT-Magnetar |
| {doc}`tde` | TDE |
| {doc}`mergers_jets` | KN_K17, KN_B19, KN-GW, GRB-Afterglow |
| {doc}`rare` | ILOT, LRN, ILRT, CART, PISN |

Some classes fit more than one family (for example SNe IIn are hydrogen-rich and interacting). Each is described
once, and the other family's page has an "Elsewhere" section that links to it.

The class numbers (`gentype`, `classid`) and the one-line summary of each class are on {doc}`../classes`.

## Three kinds of class

- **ELAsTiCC2 classes** (`gentype` below 100): the 21 classes of the ELAsTiCC2 training sample
  ({ref}`ELAsTiCC <ref-elasticc>`). Their models and population settings are copied from the public ELAsTiCC2
  README files, so that elynx data can be compared with ELAsTiCC. The reason for most of their settings is
  therefore "as in ELAsTiCC2": a note at the top of each of these class files says so, and a comment marks every
  setting where elynx differs.
- **Model variants** (`gentype` 110–150): other published models of the same kinds of object (SALT2, BayeSN,
  Hsiao, SNEMO, Nugent and Sako templates, lensed SNe Ia). They let a classifier be tested on a model it was not
  trained on. Their brightness is tuned to match the ELAsTiCC2 class of the same type.
- **Physical-model classes** (`gentype` 122–170): light curves computed with
  {ref}`redback <ref-sarin2024>` from physical parameters (ejecta mass, magnetar spin, jet energy). Where a
  published sample constrains a prior, the file names it (for example SLSN-I-Magnetar from Nicholl et al. 2017);
  the rest are our choices, marked as such next to each prior. Issue
  [#92](https://github.com/Rodot-/elynx/issues/92) reviewed them.

## Keeping this section up to date

Every class in `configs/classes/` must have a subsection here, and a test (`tests/test_model_docs.py`) fails if
one is missing. When you add or change a class:

1. write the reason for each new or changed setting as a comment next to it in the class file;
2. add or update the class's subsection (what the model is, its choices and why, options, limits);
3. build the docs and check the settings table reads well.
