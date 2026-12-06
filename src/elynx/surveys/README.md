# src/elynx/surveys
- `base.py`: `SurveySetup` container (`kind`: survey | followup | truth), `MaglimObsTable` (noise from 5-sigma limiting magnitudes), `svo_passbands` (SVO filters cached in data/passbands/svo), sky helpers.
- `rubin.py`: OpSim loader.  `ztf.py`: IRSA observation log.  `ps1.py`: synthetic PS1 3pi/MDS cadence.  `roman.py`: synthetic HLTDS.
- `euclid.py`: synthetic Euclid Wide (single visit) + Deep Fields, location free.
- `decam.py`: synthetic DES-like DECam cadence (10 SN fields shallow/deep + DES Wide), location free.
- `jwst.py`: JWST NIRCam follow-up after a survey trigger; `build_truth_bands` for noiseless-only band sets.
- `custom.py`: made-up surveys (`builder: custom`): filter shapes, schedule tiers or a visit table, depth given or
  worked out from the telescope (`CustomObsTable`). See docs/madeup_surveys.md.
