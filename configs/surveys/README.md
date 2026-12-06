# configs/surveys
Observing surveys: rubin.yaml (OpSim), ztf.yaml (IRSA log), ps1.yaml (synthetic 3pi/MDS),
roman.yaml (synthetic HLTDS), euclid.yaml (synthetic Wide + Deep Fields, location free),
decam.yaml (synthetic DES-like: 10 SN fields + DES Wide, location free).
Follow-up: jwst.yaml (NIRCam after the LSST trigger).
Truth-only bands (TRUEGRID only): euclid_truth.yaml, jwst_truth.yaml, miri_truth.yaml.
Made-up surveys (`builder: custom`) live in `madeup/`: hand-written examples in `madeup/examples/`, and sets drawn by
`elynx make-surveys` in `madeup/<set>/`. Use them by name, e.g. `madeup/examples/ground_4m`.
Any survey can also be added to an existing dataset later with `elynx add-survey`.
See docs/surveys.md and docs/datasets.md.
