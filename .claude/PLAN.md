# Project Plan: ELAsTiCC-like Multi-Survey Light Curve Dataset (LightCurveLynx)

Status: **DRAFT v2, awaiting user approval** (written 2026-12-01; v2 adds answers to the open items)

## 0. Decisions already made (from user Q&A)

| Topic | Decision |
|---|---|
| Survey epochs | **Time-shift** each survey's real/simulated pointing log so every object's explosion falls inside every survey's active window (realistic cadence, gaps, seasons and noise are kept). |
| Object selection | **Keep only objects detected in ≥1 survey** (ELAsTiCC-style trigger). Per-survey detection flags are still recorded. |
| Transient models | **Use the original ELAsTiCC/PLAsTiCC SNANA SED libraries** where obtainable (loaded via LightCurveLynx `SIMSEDModel`), with sncosmo built-ins (SALT3) where applicable. |
| Output format | **Both** SNANA-style FITS (HEAD/PHOT + DUMP/README/LIST) **and** Parquet. |
| Survey programs | Rubin: recent OpSim baseline; ZTF: public observation logs; PanSTARRS: PS1 3π + Medium Deep; Roman: simulated HLTDS. |
| Hosts / dust | Include host galaxies and Milky Way dust (plus host dust where the ELAsTiCC model used it). |
| Dataset size | Configurable. **Test: 100 per class**, written in-project. **Final: 10,000 per class**, written to `/media/rodot/NVMe/SimulatedLightCurves` (approved exception to the in-folder rule, for final data products only). |
| Redshift | Uniform in z ∈ [0.0, 4.0] for extragalactic classes by default (configurable), **truncated per class at an a-priori detectability limit z_max** (Section 7). |
| Data sources | **Only publicly accessible resources** (no NERSC for now). Missing ELAsTiCC inputs are replaced by the closest public/LightCurveLynx-supported alternative and documented. The design should let NERSC inputs be swapped in later through config. |
| PanSTARRS | Use public exposure records if available; otherwise build a **synthetic PS1 cadence** from published 3π/MDS survey statistics, or drop PS1 (it's an optional survey in config). |
| Roman footprint | Re-centring HLTDS pointings on each object is **approved**. |
| Package name | `elynx` (approved). |

## 1. Resource budget (from `neofetch`)

- CPU: Ryzen 9 5950X, 32 threads → **≤ 16 worker processes** (`num_jobs ≤ 16`).
- RAM: 64 GB → **≤ 32 GB** total. Batch sizes will be tuned to stay under this.
- GPU: RTX 5070 Ti, 16 GB → **≤ 8 GB VRAM**. Probably unused (LightCurveLynx is CPU-based, but JAX could use the GPU; if it does, I'll set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.45`).
- Disk: **< 50 GB** total for downloads plus generated data. Estimates:
  - Inputs in `data/`: OpSim ~4–8 GB, SED libraries ~5–10 GB, ZTF/PS1 logs ~1–2 GB, dust maps ~0.5 GB. Hosts are still to be determined. Total target ≤ 25 GB.
  - Final dataset: ~19 classes × 10k objects, with 4 surveys plus true fluxes and the half-day grid, in both FITS and Parquet. Estimated **~10–25 GB**. I'll measure this on the 100-per-class test and report before the final run.
- Downloads are throttled: one connection at a time, resumable (`wget -c` / `curl -C -`), with delays between requests and no parallel crawling.

## 2. Environment

- One new conda env, created inside the project (`./env`, via `conda create -p`) so it can't interfere with existing envs. Python 3.12. Channels: `conda-forge` (+ `defaults`) only.
- Packages, conda-forge first:
  - Core: `lightcurvelynx`, `sncosmo`, `astropy`, `numpy`, `pandas`, `nested-pandas`, `pyarrow`, `fitsio`.
  - Dust: `dustmaps`, `dust_extinction`, `extinction`.
  - Units/config: `synphot`, `pyyaml`.
  - CLI: `typer` or `click`.
  - Tests: `pytest`, `pytest-cov`.
  - Docs: `sphinx`, `sphinx_rtd_theme`, `myst-parser`, `sphinx-autodoc-typehints`.
  - Data access: `astroquery` (ZTF/PS1 logs).
  - pip only if a package isn't on conda-forge.
- `environment.yml` is committed for reproducibility.

## 3. Repository layout

```
LightCurves/
├── .claude/                 # my notes, plan, progress log
├── README.md
├── environment.yml
├── pyproject.toml           # installable package `elynx` (name TBD)
├── configs/                 # YAML configs
│   ├── default.yaml         # global defaults (z range, surveys, window options, output root)
│   ├── surveys/             # rubin.yaml, ztf.yaml, ps1.yaml, roman.yaml
│   ├── classes/             # one YAML per ELAsTiCC model (model source, params, rates, GENTYPE, classId)
│   └── runs/                # test_100.yaml, final_10k.yaml
├── src/elynx/
│   ├── surveys/             # ObsTable builders + time-shift logic (incl. custom PS1 ObsTable)
│   ├── models/              # class → LightCurveLynx model factories (SALT3, SIMSED, ...)
│   ├── hosts/               # host-galaxy sampling, host dust
│   ├── effects/             # MW dust (SFD) wiring
│   ├── truth/               # true model fluxes + half-day grid evaluation
│   ├── detection.py         # SNR/PHOTFLAG detection + trigger logic, pre/post-detection windowing
│   ├── io/                  # SNANA FITS writer (HEAD/PHOT/DUMP/README/LIST), Parquet writer
│   ├── pipeline.py          # orchestrates one class / one run, batching, retries until N accepted
│   └── cli.py               # user interface
├── scripts/                 # thin wrappers: download_data.py, generate.py, inspect.py, plot_lc.py
├── data/                    # downloaded inputs (each subfolder has a README.md)
│   ├── opsim/  ztf/  ps1/  roman/  sed_models/  hosts/  dustmaps/  passbands/
├── output/                  # test-run products (100/class)
├── tests/                   # pytest unit + small integration tests
└── docs/                    # Sphinx (ReadTheDocs theme) source + build
```

Every created subdirectory gets a `README.md` that I keep up to date.

## 4. Surveys (cadence and noise)

All four are wrapped as LightCurveLynx `SurveyInfo` objects and passed together to `simulate_lightcurves` (output column `survey_idx` identifies the survey).

| Survey | Source of pointings | LightCurveLynx class | Filters | Noise inputs |
|---|---|---|---|---|
| Rubin | OpSim baseline db (latest stable, e.g. `baseline_v5.x_10yrs.db`); ELAsTiCC2 used `baseline_v2.0`, configurable | `OpSim` | ugrizy | skybrightness, seeing, airmass, 5σ depth from OpSim |
| ZTF | Public ZTF science-exposure metadata from IRSA (ra, dec, obsjd, filter, maglimit, seeing, zp) | `ZTFObsTable` | g, r, i | per-exposure zp, sky, seeing |
| PanSTARRS | PS1 exposure metadata (3π + MDS fields) from MAST/PS1 DR2 (`FrameMeta`/warp metadata) if publicly queryable; otherwise a synthetic cadence built from published PS1 survey statistics (3π: ~12 epochs/filter over 4 yr; MDS: ~3-day cadence, per-filter depths from Chambers+2016), or PS1 is dropped for now | **custom `PS1ObsTable`** (subclass of `ObsTable`; PS1 isn't built into LightCurveLynx) | g, r, i, z, y (w optional) | zp, exptime, seeing, sky from metadata; PS1 camera constants |
| Roman | Synthetic HLTDS pointings following the reference survey (Rose et al. 2021 / current HLTDS definition): ~5-day cadence, wide + deep tiers, 2-yr span | `RomanObsTable` | R062, Z087, Y106, J129, H158, F184 (configurable) | published exposure times/depths |

**Time-shift algorithm** (per object, per survey):
1. Choose a survey reference window `[T0_s, T1_s]` (configurable; default is the full survey).
2. Draw the object's peak/explosion time `t0` in a common "simulation epoch" (Rubin MJDs, so Rubin needs no shift).
3. For each other survey, apply a random or fixed offset `Δ_s` that maps the object's t0 into that survey's window. Offset policy is configurable: random per object, or one fixed per-survey offset. Offsets are recorded in HEAD/DUMP as `SIM_TSHIFT_<SURVEY>`.
4. Spatial matching uses each survey's real footprint. Positions are drawn from the union/intersection footprint (configurable). By default, positions are drawn from the region where all four surveys have coverage. This is mostly limited by Roman's small HLTDS area, so for Roman the HLTDS field pattern will be re-centred on the object (documented as a limitation).

## 5. Transient classes and models (ELAsTiCC2 names, GENTYPE → classId)

Initial transient set, matching ELAsTiCC2 training model folders:

| Model folder | classId | Planned source |
|---|---|---|
| SNIa-SALT3 | 2222 | sncosmo `salt3` via `SncosmoWrapperModel` (x1, c, M_B population à la ELAsTiCC) |
| SNIa-91bg | 2226 | SNANA SIMSED (PLAsTiCC 91bg library) |
| SNIax | 2225 | SNANA SIMSED (PLAsTiCC Iax library) |
| SNII-Templates, SNII-NMF, SNII+HostXT_V19 | 2224 | SNANA NON1A templates / V19 (Vincenzi+2019) / NMF |
| SNIIn-MOSFIT, SNIIn+HostXT_V19 | 2224 | SIMSED MOSFiT IIn / V19 |
| SNIIb+HostXT_V19 | 2224 | V19 templates |
| SNIb-Templates, SNIb+HostXT_V19 | 2223 | templates / V19 |
| SNIc-Templates, SNIc+HostXT_V19, SNIcBL+HostXT_V19 | 2223 | templates / V19 |
| SLSN-I (+host / no host) | 2242 | SIMSED MOSFiT SLSN |
| TDE | 2243 | SIMSED TDE-MOSFiT (zenodo 2612896) |
| KN_K17, KN_B19 | 2232 | SIMSED Kasen 2017 / Bulla 2019 |
| ILOT | 2244 | SIMSED ILOT |
| CART | 2245 | SIMSED CART |
| PISN | 2246 | SIMSED PISN-MOSFiT |

Notes:
- **Data availability (decided):** only public resources are used for now. The PLAsTiCC model libraries (zenodo) and V19 templates are public. ELAsTiCC2-specific NERSC-only inputs (e.g. SNII-NMF, HostXT tables, HOSTLIBs) get the nearest public/LightCurveLynx-supported substitute, e.g. sncosmo built-in templates, PLAsTiCC versions, redback/MOSFiT models. Each substitution is documented in the class README and in a substitution table in the docs. The class config has a `model_source` field so NERSC libraries can be dropped in later without code changes.
- Population parameters (luminosity functions, stretch/colour, template weights) will be read from the ELAsTiCC SNANA input files (`SIMGEN_*.INPUT`, `.README`s) where public, and stored in `configs/classes/*.yaml`.
- Non-transient classes (AGN, RRL, Cepheid, EB, δSct, M-dwarf flares, dwarf novae, μLens) are **out of scope for now**. The class-config/model-factory design lets them be added later (e.g. LCLIB, PyLIMA/VBMicrolensing wrappers) without changing the pipeline.
- Rates: because the user wants a fixed N per class, ELAsTiCC volumetric rates are **not** used to set counts by default. A `--rate-weighted` option can be added.

## 6. Hosts and dust

- **MW dust:** `ExtinctionEffect` (Fitzpatrick99/CCM89, R_V = 3.1) with E(B−V) from the SFD map via `dustmaps` + `DustmapWrapper`. MWEBV is recorded in HEAD.
- **Hosts:** sample a host from a host library matched in redshift:
  - Use a **publicly downloadable** galaxy catalog with photometry and redshifts out to z ~3–4, e.g. a public cosmoDC2/DC2 or OpenUniverse2024 subset, or failing that an observed deep catalog (COSMOS2020), so `HOSTGAL_*` columns (mags, photo-z, specz, SNSEP, DDLR) can be filled.
  - The ELAsTiCC HOSTLIB can be swapped in later via config.
  - Host light is **not** added to the difference-imaging fluxes, consistent with ELAsTiCC's difference-image photometry. Hosts provide catalog columns, position offsets, and host-z/photo-z.
- **Host dust:** for the `+HostXT` models, apply a rest-frame `ExtinctionEffect` with A_V/R_V drawn from the V19 distributions.
- **z > ~3 caveat:** host libraries thin out at high z. Beyond the library's range, I'll extrapolate by z-rescaling the nearest hosts and flag those objects (`HOSTGAL_FLAG`).

## 7. Detection, trigger, and windowing

- Detection per epoch: SNR ≥ 5 in the difference flux (configurable per survey). This sets `PHOTFLAG` bit 4096. The first detection additionally gets the trigger bit (2048), as in ELAsTiCC.
- Object kept if it has ≥ N_det detections (default 2, as in ELAsTiCC's trigger) in **at least one** survey (configurable).
- **A-priori detectability cut (approved approach):** before the main run, each class gets a precomputed `z_max`.
  1. Draw a large sample of model parameters for the class (e.g. 10⁴), keeping the bright tail (e.g. the brightest 1% after host extinction = 0).
  2. Evaluate noiseless peak observer-frame magnitudes on a redshift grid 0–4 in every survey filter. This includes K-corrections, because it uses the model SED itself.
  3. Set `z_max` = the highest z where that bright-tail peak is brighter than the deepest single-epoch limiting magnitude of any enabled survey (from the ObsTables: Rubin 5σ depth, Roman deep tier, etc.), plus a safety margin (default 0.5 mag).
  4. Redshifts are drawn uniformly in `[z_min, min(4.0, z_max)]`. `z_max` is cached per class/survey-set in `data/derived/zmax_table.csv` and recorded in the model README and `A_MODEL_SUMMARY.TXT`.
  5. A cheap per-object prefilter (noiseless peak mag vs. the depth of the survey visits that actually cover it) rejects hopeless objects before the full noisy simulation.
  6. Objects that pass are then subject to the real trigger (≥1 survey, ≥2 detections). The pipeline batches until N accepted per class, with an attempt cap.
  The accepted redshift distribution therefore isn't uniform even within `[0, z_max]`. Generated z, `z_max`, and efficiencies are all reported. The cut can be disabled with `--no-zmax-cut`.
- **Pre/post-detection option:** `--pre-detection-days X --post-detection-days Y` keeps observations in `[t_first_det − X, t_last_det + Y]`. The default keeps the full ELAsTiCC-like window. This can also be set per survey.

## 8. Truth products (new features)

For every object:
1. **True model fluxes at each observation:** `flux_perfect` from LightCurveLynx (noise-free, after all effects). Written to the PHOT tables as `SIM_FLUXCAL_TRUE` (plus `SIM_MAGOBS`, as in ELAsTiCC).
2. **Half-day true-flux grid:** model band fluxes evaluated with `evaluate_bandfluxes` (same `GraphState` as the simulation, so the parameters are identical) at `t = t_start, t_start+0.5, …, t_end`.
   - The span is the light-curve duration (first to last kept observation across surveys), configurable.
   - Fluxes are given in observer frame for every filter of every enabled survey.
   - Written as a separate product per model folder: `<VERSION>_<MODEL>_TRUEGRID.parquet` (and `..._TRUEGRID.FITS.gz`).

## 9. Output organisation (mirrors ELAsTiCC2 training-sample layout)

```
<OUTPUT_ROOT>/<GENVERSION>/               # e.g. ELYNX_TRAIN_01
├── A_FORMAT.TXT                          # column definitions (extended for new columns)
├── A_MODEL_SUMMARY.TXT                   # NLC_GEN / NLC_WRITE per model, efficiencies
├── classid_gentype_map.csv
├── <GENVERSION>_<MODEL>/                 # e.g. ELYNX_TRAIN_01_SNIa-SALT3/
│   ├── <GENVERSION>_<MODEL>-0001_HEAD.FITS.gz        # one row per object (+ SIM_TSHIFT_*, DETECTED_<SURVEY>)
│   ├── <GENVERSION>_<MODEL>-0001_PHOT.FITS.gz        # all surveys; SURVEY column + BAND like "LSST-g", "ZTF-r"
│   ├── <GENVERSION>_<MODEL>-0001_TRUEGRID.FITS.gz
│   ├── ... (files split into chunks, ELAsTiCC-style, -0001..-00NN)
│   ├── <GENVERSION>_<MODEL>.DUMP         # truth table
│   ├── <GENVERSION>_<MODEL>.LIST
│   ├── <GENVERSION>_<MODEL>.README       # model, inputs, config hash, versions
│   └── parquet/
│       ├── head.parquet  phot.parquet  truegrid.parquet  (or one nested-pandas file)
```

- PHOT keeps the SNANA conventions: `MJD`, `BAND`, `PHOTFLAG`, `FLUXCAL` (ZP = 27.5), `FLUXCALERR`, `SIM_MAGOBS`, `PSF_SIG1`, `SKY_SIG`, `ZEROPT`, plus `SURVEY` and `SIM_FLUXCAL_TRUE`. The `-777` end-of-LC separator rows are kept for SNANA compatibility.
- HEAD keeps the ELAsTiCC columns (SNID, RA, DEC, MWEBV, REDSHIFT_*, HOSTGAL_*, SIM_TYPE_INDEX, SIM_*), plus per-survey `NOBS_<SURVEY>`, `DETECTED_<SURVEY>`, `SIM_TSHIFT_<SURVEY>`.
- Deviations from ELAsTiCC (multi-survey PHOT, extra truth files) are documented in `A_FORMAT.TXT` and the docs.
- AVRO alert streams are **not** produced (out of scope unless you want them).

## 10. User interface

A CLI (`elynx`, built with typer/click), with every option also settable in YAML:

```bash
elynx download --what opsim ztf ps1 roman sed dustmaps hosts   # polite, resumable
elynx generate --class SNIa-SALT3 --n 400 --surveys rubin --zmin 0.1 --zmax 0.5
elynx generate --config configs/runs/test_100.yaml               # all transient classes, 100 each
elynx generate --config configs/runs/final_10k.yaml --output /media/rodot/NVMe/SimulatedLightCurves
elynx generate --class KN_B19 --n 100 --pre-detection-days 30 --post-detection-days 60 --no-truegrid
elynx list-classes | elynx list-surveys
elynx inspect <output_dir> [--plot SNID]                         # summary stats + LC plot (with true flux and grid)
```

Other options:
- `--jobs` (capped at 16), `--batch-size`, `--seed` for reproducibility.
- `--format fits|parquet|both`.
- `--trigger-surveys`, `--min-detections`, `--snr-threshold`.
- `--time-shift random|fixed`.

## 11. Testing and version control

- `git init` at project start, with a `.gitignore` that excludes `data/`, `output/`, `env/` and the docs build. No remote is created. Commits are made at each milestone.
- pytest unit tests:
  - ObsTable builders and the time-shift math.
  - Detection/trigger flags and pre/post windowing.
  - FITS writer round-trip (HEAD/PHOT pointer integrity, `-777` separators).
  - Parquet writer.
  - Half-day grid correctness (spacing, consistency with `flux_perfect` at observed times).
  - Config parsing and CLI.
- Small end-to-end test using tiny mock ObsTables and a simple model, so it runs in seconds without the big downloads.
- `pytest -m slow` integration tests on real data (5 objects per class).

## 12. Documentation

`docs/` holds Sphinx docs with the ReadTheDocs theme and MyST markdown:
- Overview and ELAsTiCC comparison.
- Installation.
- Data download.
- Survey models and time-shift method.
- Class/model table.
- Output format reference (A_FORMAT).
- CLI reference.
- Configuration reference.
- API reference (autodoc).
- Limitations and known deviations.

It is built locally to `docs/_build/html`. A `.readthedocs.yaml` is included so it can be hosted later.

## 13. Milestones (I'll check in with you at ★)

1. **Setup:** conda env, git init, package skeleton, READMEs, CI-style `pytest` running.
2. **Data acquisition** (throttled):
   - Rubin OpSim, passbands for all 4 surveys, SFD dust map.
   - ZTF logs.
   - PS1 metadata.
   - Roman HLTDS definition.
   - PLAsTiCC/ELAsTiCC SED libraries.
   - Host library.
   Anything not publicly available is substituted (Section 5) and logged in `.claude/NOTES.md`.
3. **Surveys:** ObsTable builders (incl. custom PS1) + time-shift, validated against published depths and cadences (diagnostic plots).
4. **Models:** class factories + a-priori `z_max` table. Validate each class with noiseless light curves vs. ELAsTiCC training-sample light curves (peak mags, durations).
5. **Pipeline:** detection/trigger, windowing, truth products, writers (FITS + Parquet).
6. **CLI, tests, docs.**
7. **Test run:** 100 per class to `output/`. ★ I report detection efficiencies, runtime, disk-per-object extrapolation, and example plots, then wait for your OK.
8. **Final run:** 10k per class to `/media/rodot/NVMe/SimulatedLightCurves` within the resource caps. Then a summary, final README/docs update, and commit.

## 14. Resolved items (2026-12-01)

1. NERSC-only inputs → public substitutes only for now; swappable later.
2. PS1 exposure records → public if available, else my own synthetic cadence estimates, else drop PS1.
3. Faint classes → a-priori detectability `z_max` cut + per-object prefilter (Section 7).
4. Roman re-centring → approved.
5. Package name `elynx` → approved.

Remaining risk: some ELAsTiCC classes may only have rough public analogues (e.g. SNII-NMF, CART, ILOT). These are flagged in the docs.
