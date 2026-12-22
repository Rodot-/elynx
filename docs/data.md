# Input data

All inputs are public and are stored under `data/` (see `data/README.md`).  Downloads are made
sequentially, resumably and rate-limited.

| Input | Source | Fetch |
|---|---|---|
| Rubin cadence | OpSim `baseline_v5.3.7_10yrs.db` (Rubin sim-data, SLAC) | `scripts/download_data.sh` |
| ZTF cadence | IRSA `ztf.ztf_current_meta_sci` aggregated to one row per exposure (2019-2021) | `python scripts/fetch_ztf_obslog.py` |
| PS1 cadence | synthetic (see {doc}`surveys`) | automatic |
| Roman cadence | synthetic HLTDS (see {doc}`surveys`) | automatic |
| SED libraries | PLAsTiCC models, Zenodo 2612896 | `scripts/download_data.sh` |
| V19 CC templates | SNANA `SNDATA_ROOT`, Zenodo 23934400 | `scripts/download_data.sh data/download_list_sndata.txt` then extract `models/NON1ASED/NON1ASED.V19_CC+HostXT` |
| KN_B19 grid | POSSIS models ([Bulla 2019](#ref-bulla2019)), Google Drive folder linked from github.com/mbulla/kilonova_models | manual download to `data/sed_models/possis/`, then `python scripts/convert_possis.py data/sed_models/possis/2019_bulla data/sed_models/possis/SIMSED.KN-B19-POSSIS` |
| SN Ia model | SALT3-NIR ([Pierel et al. 2022](#ref-pierel2022)) via sncosmo | automatic |
| Host galaxies | COSMOS2020 Classic ([Weaver et al. 2022](#ref-weaver2022)), IRSA TAP; above z = 4.6 in a second file (`hosts/cosmos2020_hostlib_highz.parquet`) | `python scripts/fetch_cosmos2020_hosts.py` (then `fetch_cosmos2020_photometry.py`, `fetch_cosmos2020_restframe.py`; `fit_host_seds.py --append` fits only galaxies added since the last fit) |
| Host spectra | COSMOS2020 photometry in 37 bands (IRSA TAP), filter curves from the SVO Filter Profile Service, EAZY `corr_sfhz_13` templates (github.com/gbrammer/eazy-photoz, about 15 MB) | `python scripts/fetch_cosmos2020_photometry.py`, then `python scripts/fit_host_seds.py` (only for host spectra; templates download on first use) |
| GHOST host weights | GHOST catalogue ([Gagliano et al. 2021](#ref-gagliano2021)), 82 MB, and the NASA-Sloan Atlas v1.0.1 ([Blanton et al. 2011](#ref-blanton2011)), 2.5 GB | `python scripts/fetch_ghost.py`, then `python scripts/build_ghost_grids.py` (only to rebuild the grids shipped in `src/elynx/ghost_grids.json`; needs the host spectra) |
| Nearby hosts | NASA-Sloan Atlas v1.0.1 ([Blanton et al. 2011](#ref-blanton2011)), 2.5 GB | `python scripts/fetch_ghost.py --only nsa`, then `python scripts/build_nsa_hosts.py` (only for `hosts: {nearby: nsa}`; needs the COSMOS2020 host spectra) |
| Host-galaxy images | GalSim COSMOS 25.2 sample (HST ACS F814W, the GREAT3 training sample; [Mandelbaum et al. 2014](#ref-mandelbaum2014)), 6 GB | `galsim_download_cosmos -s 25.2 -d data/galsim_cosmos --nolink` (only for `elynx add-host-images`) |
| Real host images | Legacy Surveys DR10 bricks, Pan-STARRS1 3π stacks, SDSS DR17 frames, ZTF reference images covering COSMOS, about 18 GB; COSMOS-Web DR1 JWST mosaics ([Franco et al. 2026](#ref-franco2026)), 59 GB | `python scripts/fetch_host_image_sources.py SURVEY` into `ELYNX_HOST_IMAGE_SOURCES` (only for `elynx add-real-host-images`) |
| Atmosphere (made-up ground surveys) | Rubin standard atmosphere ([lsst/throughputs](#ref-rubin-throughputs)) and Gemini ATRAN curves for Cerro Pachón ([Lord 1992](#ref-lord1992)), about 2 MB | `python scripts/fetch_atmosphere.py` |
| Calibration star (per-visit atmosphere) | The Sun's CALSPEC spectrum, `sun_mod_001` ([Bohlin et al. 2014](#ref-bohlin2014)), 1.2 MB, in `stars/` | `python scripts/fetch_star_spectrum.py` |
| Spectrograph and SNANA efficiency tables | SNANA `SNDATA_ROOT`, Zenodo 23934400: `spectrograph_tables/` (4MOST, for {doc}`spectra`), `models/searcheff/`, `models/lensing/` | `python scripts/fetch_sndata_root.py` (one 2.6 GB download, reused) |
| Photo-z errors | LSST photo-z library of [Graham et al. 2018](#ref-graham2018) (PLAsTiCC Zenodo) | `scripts/download_data.sh` |
| Milky Way dust | SFD98 maps (sfddata mirror) | see `data/dustmaps/README.md` |
| ELAsTiCC2 settings | public ELAsTiCC2 training-set READMEs | stored in `data/derived/elasticc2_readmes` |

Total size of `data/` is about 13 GB, or 19 GB with the GalSim sample (the SNDATA_ROOT archive accounts for 2.6 GB and can be
deleted after extracting the V19 templates).
