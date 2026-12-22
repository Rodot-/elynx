# src/elynx

| Module | Purpose |
|---|---|
| `__init__.py` | project paths; redirects library caches into `data/cache` |
| `config.py` | YAML config loading/merging, class & survey config lookup |
| `surveys/` | survey builders (Rubin OpSim, ZTF log, synthetic PS1, Roman HLTDS, Euclid, DECam/DES; JWST follow-up; truth-only bands; made-up surveys) |
| `augment.py` | `elynx add-survey`: rebuild objects from HEAD and add a survey's observations to an existing dataset |
| `models/` | SED library loading and LightCurveLynx model factories per class |
| `hosts.py` | COSMOS2020 host galaxies, photo-z, SFD Milky Way dust |
| `host_images.py` | `elynx add-host-images`: HST and smooth-model pictures of host galaxies (GalSim), turned to fit the offsets |
| `real_host_images.py` | `elynx add-real-host-images`: real stamps of each host cut from Legacy Surveys, Pan-STARRS1, SDSS, ZTF and JWST (COSMOS-Web) tiles |
| `simulate.py` | per-object multi-survey simulation driver (time shifts, noise, trigger, truth grid) |
| `rates.py` | volumetric rates, rate-based redshift sampling, expected yields, class-size allocation |
| `zmax.py` | a-priori detectability redshift limit per class |
| `io.py` | SNANA FITS / Parquet / DUMP / README writers with provenance metadata; `output_format.txt` column reference |
| `pipeline.py` | config -> surveys -> class sizes -> classes -> files; run modes (create/overwrite/append/resume), A_DATASET.json, A_HISTORY.TXT |
| `cli.py` | `elynx` command-line interface |
| `cards.py` | `elynx survey-cards`: write survey cards (filter curves, depth, PSF width, pixel size) for `elynx_data` |
| `madeup.py` | `elynx make-surveys`: draw random made-up surveys from a recipe, check they are possible, estimate size |
| `plotting.py` | quick-look light-curve plots |
