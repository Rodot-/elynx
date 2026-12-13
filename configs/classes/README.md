# configs/classes
One file per simulated class (schema: docs/classes.md).  The 21 ELAsTiCC2 classes follow the
public ELAsTiCC2 READMEs (data/derived/elasticc2_readmes), including their `rate` blocks (DNDZ).
GENTYPE >= 100: model-variant classes added in elynx (SALT2, BayeSN, Hsiao, Nugent templates,
lensed SNe Ia) and the redback classes (Ibn/Icn, FBOT/LFBOT, magnetar SLSN, shock cooling, GRB afterglow).  Rates: docs/rates.md.
Every class has a subsection in docs/models/ (one page per family), whose settings table is read from the file
here: write the reason for a setting as a comment next to it (tests/test_model_docs.py checks every class is
documented).
