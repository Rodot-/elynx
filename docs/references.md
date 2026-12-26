# References

Papers, data sets and software that elynx and its documentation use. Each entry says where it is used.
Short citations elsewhere in the docs (such as "Kessler et al. 2019") link here.

Links go to arXiv, the journal (DOI) or the NASA ADS record. If you publish work that uses elynx data, see
[How to cite](#how-to-cite) at the end. The same references are in `docs/references.bib` (BibTeX from NASA ADS, one
entry per reference here, keyed by its anchor: `kessler2019`); a test checks that the two match. Add a reference to
both.

## Simulation tools

(ref-dai2026)=
**Dai, M., et al. 2026**, *LightCurveLynx: Forward Modeling of Time-Domain Surveys with Application to ZTF SN Ia
DR2*, [arXiv:2604.07134](https://arxiv.org/abs/2604.07134).
With **Kubica, J., et al.** (in review), *LightCurveLynx: Fast and Nimble Time Domain Simulation for Astronomical
Surveys*. Software: [lightcurvelynx.readthedocs.io](https://lightcurvelynx.readthedocs.io/).
*Used in:* the whole simulator (models, observation tables, noise, passbands); `elynx.simulate`, `elynx.surveys`.

(ref-kessler2009)=
**Kessler, R., et al. 2009**, *SNANA: A Public Software Package for Supernova Analysis*, PASP 121, 1028,
[arXiv:0908.4280](https://arxiv.org/abs/0908.4280).
*Used in:* the output format (`HEAD`/`PHOT` FITS), SIMSED and NON1A libraries, the `GENAV_WV07` and `CC_S15` options
({doc}`output_format`, {doc}`classes`, {doc}`rates`).

(ref-jones2017)=
**Jones, D. O., Scolnic, D. M., Riess, A. G., et al. 2017**, *Measuring the Properties of Dark Energy with
Photometrically Classified Pan-STARRS Supernovae. I.*, ApJ 843, 6,
[doi:10.3847/1538-4357/aa767b](https://doi.org/10.3847/1538-4357/aa767b).
*Used in:* the Pan-STARRS1 detection efficiency ({doc}`surveys`).

(ref-scolnic2018)=
**Scolnic, D. M., Jones, D. O., Rest, A., et al. 2018**, *The Complete Light-curve Sample of Spectroscopically
Confirmed SNe Ia from Pan-STARRS1 and Cosmological Constraints from the Combined Pantheon Sample*, ApJ 859,
101, [doi:10.3847/1538-4357/aab9bb](https://doi.org/10.3847/1538-4357/aab9bb).
*Used in:* the Pan-STARRS1 detection efficiency ({doc}`surveys`).

(ref-kessler2019)=
**Kessler, R., et al. 2019**, *Models and Simulations for the Photometric LSST Astronomical Time Series
Classification Challenge (PLAsTiCC)*, PASP 131, 094501, [arXiv:1903.11756](https://arxiv.org/abs/1903.11756).
Model files: [Zenodo 2612896](https://doi.org/10.5281/zenodo.2612896).
*Used in:* most transient SED libraries ({doc}`classes`, {doc}`data`), and the efficiency files of the
`elasticc` spec-z model ({doc}`hosts`).

(ref-davis2011)=
**Davis, T. M., Hui, L., Frieman, J. A., et al. 2011**, *The Effect of Peculiar Velocities on Supernova
Cosmology*, ApJ 741, 67, [doi:10.1088/0004-637X/741/1/67](https://doi.org/10.1088/0004-637X/741/1/67).
*Used in:* peculiar velocities ({doc}`simulation`).

(ref-elasticc)=
**ELAsTiCC team (DESC)**, *The Extended LSST Astronomical Time-series Classification Challenge*,
[project page](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/). No overview paper yet.
*Used in:* class names and numbers, population settings and the file layout ({doc}`classes`, {doc}`output_format`).

## Surveys

### Rubin Observatory (LSST)

(ref-ivezic2019)=
**Ivezić, Ž., et al. 2019**, *LSST: From Science Drivers to Reference Design and Anticipated Data Products*,
ApJ 873, 111, [arXiv:0805.2366](https://arxiv.org/abs/0805.2366).
*Used in:* the LSST survey card (6.42 m effective aperture), sky brightness of made-up ground surveys
(`elynx.cards`, `elynx.surveys.custom`).

(ref-bianco2022)=
**Bianco, F. B., et al. 2022**, *Optimization of the Observing Cadence for the Rubin Observatory Legacy Survey of
Space and Time*, ApJS 258, 1, [arXiv:2108.01683](https://arxiv.org/abs/2108.01683).
Cadence: OpSim `baseline_v5.3.7_10yrs` from the Rubin sim-data release.
*Used in:* the Rubin cadence ({doc}`surveys`, {doc}`data`).

(ref-jones2018)=
**Jones, R. L., et al. 2018**, *The Large Synoptic Survey Telescope as a Near-Earth Object discovery machine*,
Icarus 303, 181, [arXiv:1711.10621](https://arxiv.org/abs/1711.10621).
*Used in:* LSST's density of false detections, its design value of at most 450 per square degree per visit
({doc}`simulation`, `elynx.bogus`).

### Zwicky Transient Facility (ZTF)

(ref-bellm2019)=
**Bellm, E. C., et al. 2019**, *The Zwicky Transient Facility: System Overview, Performance, and First Results*,
PASP 131, 018002, [arXiv:1902.01932](https://arxiv.org/abs/1902.01932).
*Used in:* the ZTF survey and survey card, real ZTF host images (`elynx.surveys.ztf`, `elynx.real_host_images`).

(ref-masci2019)=
**Masci, F. J., et al. 2019**, *The Zwicky Transient Facility: Data Processing, Products, and Archive*,
PASP 131, 018003, [arXiv:1902.01872](https://arxiv.org/abs/1902.01872).
Observation log from IRSA (`ztf.ztf_current_meta_sci`).
*Used in:* the ZTF cadence and reference images ({doc}`data`, `elynx.real_host_images`).

(ref-duev2019)=
**Duev, D. A., et al. 2019**, *Real-bogus classification for the Zwicky Transient Facility using deep learning*,
MNRAS 489, 3582, [arXiv:1907.11259](https://arxiv.org/abs/1907.11259).
*Used in:* ZTF's density of false detections, a rough value from its candidate counts ({doc}`simulation`,
`elynx.bogus`).

### Pan-STARRS1 (PS1)

(ref-chambers2016)=
**Chambers, K. C., et al. 2016**, *The Pan-STARRS1 Surveys*, [arXiv:1612.05560](https://arxiv.org/abs/1612.05560).
*Used in:* the PS1 cadence and depths, survey card, real PS1 host images ({doc}`surveys`, `elynx.surveys.ps1`).

(ref-tonry2012)=
**Tonry, J. L., et al. 2012**, *The Pan-STARRS1 Photometric System*, ApJ 750, 99,
[arXiv:1203.0297](https://arxiv.org/abs/1203.0297).
*Used in:* PS1 zero points (`elynx.surveys.ps1`).

(ref-waters2020)=
**Waters, C. Z., et al. 2020**, *Pan-STARRS Pixel Processing: Detrending, Warping, Stacking*, ApJS 251, 4,
[arXiv:1612.05245](https://arxiv.org/abs/1612.05245).
*Used in:* real PS1 host images (`elynx.real_host_images`).

### Nancy Grace Roman Space Telescope

(ref-spergel2015)=
**Spergel, D., et al. 2015**, *Wide-Field InfrarRed Survey Telescope-Astrophysics Focused Telescope Assets
WFIRST-AFTA 2015 Report*, [arXiv:1503.03757](https://arxiv.org/abs/1503.03757).
*Used in:* the Roman survey card.

(ref-rose2021)=
**Rose, B. M., et al. 2021**, *A Reference Survey for Supernova Cosmology with the Nancy Grace Roman Space
Telescope*, [arXiv:2111.03081](https://arxiv.org/abs/2111.03081).
*Used in:* the Roman High Latitude Time Domain Survey design ({doc}`surveys`, `elynx.surveys.roman`).

(ref-rose2025)=
**Rose, B. M., et al. 2025**, ApJ 988, 65,
[ADS 2025ApJ...988...65R](https://ui.adsabs.harvard.edu/abs/2025ApJ...988...65R/abstract).
*Used in:* the Roman MultiAccum read noise (eq. 9 and 10), through LightCurveLynx ({doc}`surveys`,
{doc}`limitations`).

### Euclid

(ref-mellier2025)=
**Euclid Collaboration: Mellier, Y., et al. 2025**, *Euclid. I. Overview of the Euclid mission*, A&A 697, A1,
[arXiv:2405.13491](https://arxiv.org/abs/2405.13491). (The survey card says 2024, the arXiv year.)
*Used in:* the Euclid survey and survey card (`elynx.surveys.euclid`, `elynx.cards`).

(ref-scaramella2022)=
**Euclid Collaboration: Scaramella, R., et al. 2022**, *Euclid preparation. I. The Euclid Wide Survey*,
A&A 662, A112, [arXiv:2108.01201](https://arxiv.org/abs/2108.01201).
*Used in:* the Euclid Wide and Deep survey layout (`elynx.surveys.euclid`).

### Dark Energy Camera (DECam) and the Dark Energy Survey (DES)

(ref-flaugher2015)=
**Flaugher, B., et al. 2015**, *The Dark Energy Camera*, AJ 150, 150,
[arXiv:1504.02900](https://arxiv.org/abs/1504.02900).
*Used in:* the DECam survey card.

(ref-kessler2015)=
**Kessler, R., et al. 2015**, *The Difference Imaging Pipeline for the Transient Search in the Dark Energy
Survey*, AJ 150, 172, [arXiv:1507.05137](https://arxiv.org/abs/1507.05137).
*Used in:* the DES supernova field depths and the DES detection efficiency ({doc}`surveys`, `elynx.surveys.decam`).

(ref-smith2020)=
**Smith, M., et al. 2020**, *First Cosmology Results using Supernovae Ia from the Dark Energy Survey: Survey
Overview, Performance, and Supernova Spectroscopy*, AJ 160, 267, [arXiv:2001.11294](https://arxiv.org/abs/2001.11294).
*Used in:* the DES supernova fields ({doc}`surveys`, `elynx.surveys.decam`).

(ref-groot2024)=
**Groot, P. J., et al. 2024**, *The BlackGEM Telescope Array. I. Overview*, PASP 136, 115003,
[arXiv:2405.18923](https://arxiv.org/abs/2405.18923).
*Used in:* the BlackGEM survey: measured filter curves (Table 5), telescope and camera numbers ({doc}`surveys`,
`elynx.surveys.blackgem`, `scripts/fetch_blackgem_filters.py`).

(ref-des2024)=
**DES Collaboration 2024**, *The Dark Energy Survey: Cosmology Results with ~1500 New High-redshift Type Ia
Supernovae Using the Full 5 yr Data Set*, ApJL 973, L14, [arXiv:2401.02929](https://arxiv.org/abs/2401.02929).
*Used in:* the DES supernova fields (`elynx.surveys.decam`).

(ref-abbott2018)=
**Abbott, T. M. C., et al. 2018**, *The Dark Energy Survey: Data Release 1*, ApJS 239, 18,
[arXiv:1801.03181](https://arxiv.org/abs/1801.03181); and **Abbott, T. M. C., et al. 2021**, *The Dark Energy
Survey Data Release 2*, ApJS 255, 20, [arXiv:2101.05765](https://arxiv.org/abs/2101.05765).
*Used in:* the DES Wide survey (`elynx.surveys.decam`).

### James Webb Space Telescope (JWST)

(ref-gardner2023)=
**Gardner, J. P., et al. 2023**, *The James Webb Space Telescope Mission*, PASP 135, 068001,
[arXiv:2304.04869](https://arxiv.org/abs/2304.04869).
*Used in:* the JWST survey card. NIRCam depths come from the JWST user documentation (JDox) sensitivity table.

### Neil Gehrels Swift Observatory (UVOT)

(ref-roming2005)=
**Roming, P. W. A., et al. 2005**, *The Swift Ultra-Violet/Optical Telescope*, Space Sci. Rev. 120, 95,
[arXiv:astro-ph/0507413](https://arxiv.org/abs/astro-ph/0507413).
*Used in:* the Swift survey card (30 cm telescope).

(ref-breeveld2010)=
**Breeveld, A. A., et al. 2010**, *Further calibration of the Swift ultraviolet/optical telescope*, MNRAS 406,
1687, [arXiv:1004.2448](https://arxiv.org/abs/1004.2448).
*Used in:* `elynx/surveys/swift.py`: median sky background per filter (Table 4) and PSF widths (Table 1).

(ref-breeveld2011)=
**Breeveld, A. A., et al. 2011**, *An updated ultraviolet calibration for the Swift/UVOT*, AIP Conf. Proc. 1358,
373, [arXiv:1102.4717](https://arxiv.org/abs/1102.4717).
*Used in:* `elynx/surveys/swift.py`: AB zero points; the UVOT filter curves (via the SVO filter service).

(ref-brown2014)=
**Brown, P. J., et al. 2014**, *SOUSA: the Swift Optical/Ultraviolet Supernova Archive*, Ap&SS 354, 89,
[arXiv:1407.3808](https://arxiv.org/abs/1407.3808).
*Used in:* `elynx/surveys/swift.py`: the supernova filter mode's exposure split, the visit schedule, the
saturation limit and the redshift option.

### ATLAS

(ref-tonry2018)=
**Tonry, J. L., et al. 2018**, *ATLAS: A High-cadence All-sky Survey System*, PASP 130, 064505,
[doi:10.1088/1538-3873/aabadf](https://doi.org/10.1088/1538-3873/aabadf).
*Used in:* the ATLAS units, schedule, filters and camera (`elynx.surveys.atlas`, {doc}`surveys`).

(ref-smith2020atlas)=
**Smith, K. W., et al. 2020**, *Design and Operation of the ATLAS Transient Science Server*, PASP 132, 085002,
[doi:10.1088/1538-3873/ab936e](https://doi.org/10.1088/1538-3873/ab936e).
*Used in:* the ATLAS depths per exposure (`elynx.surveys.atlas`).

### SkyMapper

(ref-onken2024)=
**Onken, C. A., et al. 2024**, *SkyMapper Southern Survey: Data Release 4*, PASA 41, e061,
[doi:10.1017/pasa.2024.53](https://doi.org/10.1017/pasa.2024.53).
*Used in:* the SkyMapper exposures, gain and read noise (`elynx.surveys.skymapper`,
`scripts/fetch_skymapper_visits.py`).

(ref-bessell2011)=
**Bessell, M., et al. 2011**, *SkyMapper Filter Set: Design and Fabrication of Large-Scale Optical Filters*, PASP
123, 789, [doi:10.1086/660849](https://doi.org/10.1086/660849).
*Used in:* the SkyMapper filter curves (via the SVO filter service).

### Imaging surveys used for host images

(ref-dey2019)=
**Dey, A., et al. 2019**, *Overview of the DESI Legacy Imaging Surveys*, AJ 157, 168,
[arXiv:1804.08657](https://arxiv.org/abs/1804.08657). Images from Data Release 10.
*Used in:* real Legacy Surveys host images ({doc}`host_images`, `elynx.real_host_images`).

(ref-casey2023)=
**Casey, C. M., et al. 2023**, *COSMOS-Web: An Overview of the JWST Cosmic Origins Survey*, ApJ 954, 31,
[arXiv:2211.07865](https://arxiv.org/abs/2211.07865).
*Used in:* real JWST host images ({doc}`host_images`).

(ref-franco2026)=
**Franco, M., et al. 2026**, *COSMOS-Web: Comprehensive Data Reduction for Wide-area JWST NIRCam Imaging*, ApJ 999,
200, [arXiv:2506.03256](https://arxiv.org/abs/2506.03256). The DR1 NIRCam mosaics, from the
[COSMOS2025 portal](https://cosmos2025.iap.fr/), hosted on the CANDIDE cluster at the Institut d'Astrophysique de Paris.
*Used in:* real JWST host images ({doc}`host_images`, `elynx.real_host_images`).

(ref-shuntov2025)=
**Shuntov, M., et al. 2025**, *COSMOS2025: The COSMOS-Web galaxy catalog of photometry, morphology, redshifts, and
physical parameters from JWST, HST, and ground-based imaging*, A&A 704, A339,
[arXiv:2506.03243](https://arxiv.org/abs/2506.03243). The data release the mosaics come with.
*Used in:* real JWST host images ({doc}`host_images`).

(ref-flewelling2020)=
**Flewelling, H. A., et al. 2020**, *The Pan-STARRS1 Database and Data Products*, ApJS 251, 7,
[arXiv:1612.05243](https://arxiv.org/abs/1612.05243).
*Used in:* real PS1 3π stack images ({doc}`host_images`).

(ref-york2000)=
**York, D. G., et al. 2000**, *The Sloan Digital Sky Survey: Technical Summary*, AJ 120, 1579,
[arXiv:astro-ph/0006396](https://arxiv.org/abs/astro-ph/0006396); and **Abdurro'uf, et al. 2022**, *The
Seventeenth Data Release of the Sloan Digital Sky Surveys*, ApJS 259, 35,
[arXiv:2112.02026](https://arxiv.org/abs/2112.02026).
*Used in:* real SDSS host images ({doc}`host_images`, `elynx.real_host_images`).

### Filters and sky

(ref-rodrigo2020)=
**Rodrigo, C., Solano, E., & Bayo, A. 2012**, *SVO Filter Profile Service*, IVOA Working Draft
([ADS](https://ui.adsabs.harvard.edu/abs/2012ivoa.rept.1015R/abstract)); and **Rodrigo, C., & Solano, E. 2020**,
*The SVO Filter Profile Service*, XIV.0 Scientific Meeting of the Spanish Astronomical Society, 182
([ADS](https://ui.adsabs.harvard.edu/abs/2020sea..confE.182R/abstract)).
Service: [svo2.cab.inta-csic.es/theory/fps](http://svo2.cab.inta-csic.es/theory/fps/).
*Used in:* Euclid, DECam and JWST filters, and the real filters used by made-up surveys ({doc}`surveys`,
{doc}`madeup_surveys`).

(ref-leinert1998)=
**Leinert, Ch., et al. 1998**, *The 1997 reference of diffuse night sky brightness*, A&AS 127, 1
([ADS](https://ui.adsabs.harvard.edu/abs/1998A%26AS..127....1L/abstract)); and **Aldering, G. 2001**, *SNAP Sky
Background at the North Ecliptic Pole*, LBNL report LBNL-51157.
*Used in:* sky brightness of made-up surveys (`elynx.surveys.custom`).

### Atmosphere

(ref-rubin-throughputs)=
**Rubin Observatory, `lsst/throughputs`**, the standard atmosphere `atmos/atmos_10.dat` (MODTRAN, D. Burke 2010),
[github.com/lsst/throughputs](https://github.com/lsst/throughputs).
*Used in:* the optical atmosphere of made-up ground surveys ({doc}`madeup_surveys`, `elynx.atmosphere`).

(ref-lord1992)=
**Lord, S. D. 1992**, *A New Software Tool for Computing Earth's Atmospheric Transmission of Near- and Far-Infrared
Radiation*, NASA Technical Memorandum 103957,
[ADS 1992nstc.rept.....L](https://ui.adsabs.harvard.edu/abs/1992nstc.rept.....L/abstract); the ATRAN curves for Cerro
Pachón published by the
[Gemini Observatory](https://www.gemini.edu/observing/telescopes-and-sites/sites#Transmission).
*Used in:* the near-infrared atmosphere of made-up ground surveys ({doc}`madeup_surveys`, `elynx.atmosphere`).

(ref-bohlin2014)=
**Bohlin, R. C., Gordon, K. D., & Tremblay, P.-E. 2014**, *Techniques and Review of Absolute Flux Calibration from the
Ultraviolet to the Mid-Infrared*, PASP 126, 711, [doi:10.1086/677655](https://doi.org/10.1086/677655). The CALSPEC
spectra; elynx uses the Sun's (`sun_mod_001`) from
[STScI](https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/).
*Used in:* the calibration star of the per-visit atmosphere ({doc}`madeup_surveys`, `elynx.visit_atmosphere`).

(ref-andreoni2024)=
**Andreoni, I., et al. 2024**, *Rubin ToO 2024: Envisioning the Vera C. Rubin Observatory LSST Target of
Opportunity program*, [arXiv:2411.04793](https://arxiv.org/abs/2411.04793).
*Used in:* the Rubin ToO follow-up of GW alerts (`rubin_too`), the O5 BNS range used by KN-GW ({doc}`surveys`,
{doc}`models/mergers_jets`).

## Transient models

### Type Ia supernovae

(ref-kenworthy2021)=
**Kenworthy, W. D., et al. 2021**, *SALT3: An Improved Type Ia Supernova Model for Measuring Cosmic Distances*,
ApJ 923, 265, [arXiv:2104.07795](https://arxiv.org/abs/2104.07795).
*Used in:* SNIa-SALT3, SNIa-Lensed ({doc}`classes`).

(ref-pierel2018)=
**Pierel, J. D. R., et al. 2018**, *Extending Supernova Spectral Templates for Next-generation Space Telescope
Observations*, PASP 130, 114504, [arXiv:1808.02534](https://arxiv.org/abs/1808.02534). Templates in sncosmo
(`snana-*`, version 2.0).
*Used in:* classes SNII-P18 and SNIbc-P18 ({doc}`classes`).

(ref-pierel2022)=
**Pierel, J. D. R., et al. 2022**, *SALT3-NIR: Taking the Open-source Type Ia Supernova Model to Longer
Wavelengths for Next-generation Cosmological Measurements*, ApJ 939, 11,
[arXiv:2209.05594](https://arxiv.org/abs/2209.05594).
*Used in:* the SALT3-NIR model used by SNIa-SALT3 ({doc}`data`).

(ref-fremling2020)=
**Fremling, C., et al. 2020**, *The Zwicky Transient Facility Bright Transient Survey. I. Spectroscopic
Classification and the Redshift Completeness of Local Galaxy Catalogs*, ApJ 895, 32,
[arXiv:1910.12973](https://arxiv.org/abs/1910.12973).
*Used in:* benchmark T14 ({doc}`benchmarks`).

(ref-perley2020)=
**Perley, D. A., et al. 2020**, *The Zwicky Transient Facility Bright Transient Survey. II. A Public Statistical
Sample for Exploring Supernova Demographics*, ApJ 904, 35, [arXiv:2009.01242](https://arxiv.org/abs/2009.01242).
*Used in:* benchmark T14 ({doc}`benchmarks`).

(ref-guy2007)=
**Guy, J., et al. 2007**, *SALT2: using distant supernovae to improve the use of type Ia supernovae as distance
indicators*, A&A 466, 11, [arXiv:astro-ph/0701828](https://arxiv.org/abs/astro-ph/0701828); with the K21
retraining of **Taylor, G., et al. 2021**, MNRAS 504, 4111, [arXiv:2102.05678](https://arxiv.org/abs/2102.05678).
*Used in:* SNIa-SALT2 ({doc}`classes`).

(ref-scolnic2016)=
**Scolnic, D., & Kessler, R. 2016**, *Measuring Type Ia Supernova Populations of Stretch and Color and Predicting
Distance Biases*, ApJL 822, L35, [arXiv:1603.01559](https://arxiv.org/abs/1603.01559).
*Used in:* the SALT3 stretch and colour distributions (SK16, {doc}`classes`).

(ref-mandel2022)=
**Mandel, K. S., et al. 2022**, *A hierarchical Bayesian SED model for Type Ia supernovae in the optical to
near-infrared*, MNRAS 510, 3939, [arXiv:2008.07538](https://arxiv.org/abs/2008.07538).
*Used in:* SNIa-BayeSN, the M20 model via LightCurveLynx (`elynx.models.factory`), and its host-dust population
($\tau_A$ = 0.329, $R_V$ = 2.9) for the template SN Ia variants; SNIa-BayeSN's own $R_V$ = 2.9.

(ref-thorp2022)=
**Thorp, S., & Mandel, K. S. 2022**, *Constraining the SN Ia host galaxy dust law distribution and mass step:
hierarchical BayeSN analysis of optical and near-infrared light curves*, MNRAS 517, 2360,
[arXiv:2209.10552](https://arxiv.org/abs/2209.10552).
*Used in:* the optional per-object $R_V$ population for SN Ia classes (mean 2.59, spread 0.62; {doc}`models/shared`).

(ref-ward2023)=
**Ward, S. M., et al. 2023**, *Relative Intrinsic Scatter in Hierarchical Type Ia Supernova Sibling Analyses:
Application to SNe 2021hpr, 1997bq, and 2008fv in NGC 3147*, ApJ 956, 111,
[arXiv:2209.10558](https://arxiv.org/abs/2209.10558).
*Used in:* SNIa-BayeSN's host-dust $\tau_A$ = 0.252, the population of the BayeSN W22 model.

(ref-hsiao2007)=
**Hsiao, E. Y., et al. 2007**, *K-Corrections and Spectral Templates of Type Ia Supernovae*, ApJ 663, 1187,
[arXiv:astro-ph/0703529](https://arxiv.org/abs/astro-ph/0703529).
*Used in:* SNIa-Hsiao and the BayeSN base template ({doc}`classes`).

(ref-nugent2002)=
**Nugent, P., Kim, A., & Perlmutter, S. 2002**, *K-Corrections and Extinction Corrections for Type Ia
Supernovae*, PASP 114, 803, [arXiv:astro-ph/0205351](https://arxiv.org/abs/astro-ph/0205351).
Templates: [Peter Nugent's spectral templates](https://c3.lbl.gov/nugent/nugent_templates.html), through sncosmo.
*Used in:* the Nugent classes ({doc}`classes`).

### Core-collapse supernovae

(ref-vincenzi2019)=
**Vincenzi, M., et al. 2019**, *Spectrophotometric templates for core-collapse supernovae and their application in
simulations of time-domain surveys*, MNRAS 489, 5802, [arXiv:1908.05228](https://arxiv.org/abs/1908.05228).
Files from SNANA's `SNDATA_ROOT` (Zenodo).
*Used in:* the `+HostXT_V19` classes ({doc}`classes`, {doc}`data`).

(ref-sako2011)=
**Sako, M., et al. 2011**, *Photometric Type Ia Supernova Candidates from the Three-year SDSS-II SN Survey Data*,
ApJ 738, 162, [arXiv:1107.5106](https://arxiv.org/abs/1107.5106). Templates in sncosmo (`s11-*`).
*Used in:* classes SNII-s11 and SNIbc-s11 (retired; {doc}`classes`).

(ref-saunders2018)=
**Saunders, C., et al. 2018**, *SNEMO: Improved Empirical Models for Type Ia Supernovae*, ApJ 869, 167,
[arXiv:1810.09476](https://arxiv.org/abs/1810.09476). Model in sncosmo (`snemo7`); per-supernova coefficients from the
[SNfactory SNEMO page](https://snfactory.lbl.gov/snemo/).
*Used in:* class SNIa-SNEMO ({doc}`classes`).

(ref-li2011)=
**Li, W., et al. 2011**, *Nearby supernova rates from the Lick Observatory Supernova Search - II. The observed
luminosity functions and fractions of supernovae in a complete sample*, MNRAS 412, 1441,
[doi:10.1111/j.1365-2966.2011.18160.x](https://doi.org/10.1111/j.1365-2966.2011.18160.x).
*Used in:* the share of 1991T-like SNe Ia (SNIa-91T-Nugent; {doc}`models/sn_ia`).

(ref-richardson2014)=
**Richardson, D., et al. 2014**, *Absolute-magnitude Distributions of Supernovae*, AJ 147, 118,
[arXiv:1403.5755](https://arxiv.org/abs/1403.5755).
*Used in:* peak brightness of the model-variant classes ({doc}`classes`).

(ref-wood-vasey2007)=
**Wood-Vasey, W. M., et al. 2007**, *Observational Constraints on the Nature of Dark Energy: First Cosmological
Results from the ESSENCE Supernova Survey*, ApJ 666, 694, [arXiv:astro-ph/0701041](https://arxiv.org/abs/astro-ph/0701041).
*Used in:* host dust distribution (`GENAV_WV07`; {doc}`classes`, `elynx.models.factory`).

### MOSFiT models

(ref-guillochon2018)=
**Guillochon, J., et al. 2018**, *MOSFiT: Modular Open Source Fitter for Transients*, ApJS 236, 6,
[arXiv:1710.02145](https://arxiv.org/abs/1710.02145).
*Used in:* the SIMSED MOSFiT libraries (SNIIn, SLSN-I, TDE, ILOT, CART, PISN) from PLAsTiCC ({doc}`classes`).

(ref-nicholl2017)=
**Nicholl, M., Guillochon, J., & Berger, E. 2017**, *The Magnetar Model for Type I Superluminous Supernovae. I.
Bayesian Analysis of the Full Multicolor Light-curve Sample with MOSFiT*, ApJ 850, 55,
[arXiv:1706.00825](https://arxiv.org/abs/1706.00825).
*Used in:* SLSN-I, and the SLSN-I-Magnetar priors and UV cutoff ({doc}`models/luminous_fast`).

(ref-mockler2019)=
**Mockler, B., Guillochon, J., & Ramirez-Ruiz, E. 2019**, *Weighing Black Holes Using Tidal Disruption Events*,
ApJ 872, 151, [arXiv:1801.08221](https://arxiv.org/abs/1801.08221).
*Used in:* TDE ({doc}`classes`).

### Kilonovae

(ref-kasen2017)=
**Kasen, D., et al. 2017**, *Origin of the heavy elements in binary neutron-star mergers from a
gravitational-wave event*, Nature 551, 80, [arXiv:1710.05463](https://arxiv.org/abs/1710.05463).
*Used in:* KN_K17 ({doc}`classes`).

(ref-bulla2019)=
**Bulla, M. 2019**, *POSSIS: predicting spectra, light curves, and polarization for multidimensional models of
supernovae and kilonovae*, MNRAS 489, 5037, [arXiv:1906.04205](https://arxiv.org/abs/1906.04205).
Model grid: [github.com/mbulla/kilonova_models](https://github.com/mbulla/kilonova_models).
*Used in:* KN_B19 ({doc}`classes`, {doc}`data`).

(ref-dhawan2020)=
**Dhawan, S., Bulla, M., et al. 2020**, ApJ 888, 67
([ADS](https://ui.adsabs.harvard.edu/abs/2020ApJ...888...67D/abstract)).
*Used in:* KN_B19 settings ({doc}`classes`).

### redback models

(ref-sarin2024)=
**Sarin, N., et al. 2024**, *Redback: a Bayesian inference software package for electromagnetic transients*,
MNRAS 531, 1203, [arXiv:2308.12806](https://arxiv.org/abs/2308.12806).
*Used in:* all redback classes ({doc}`classes`, `elynx.models.redback_lib`). The individual redback models cite
their own papers in the redback documentation; the main ones used here are below.

(ref-ryan2020)=
**Ryan, G., et al. 2020**, *Gamma-Ray Burst Afterglows in the Multimessenger Era: Numerical Models and Closed-form
Light-curve Approximations*, ApJ 896, 166, [arXiv:1909.11691](https://arxiv.org/abs/1909.11691) (afterglowpy).
*Used in:* GRB-Afterglow.

(ref-chatzopoulos2012)=
**Chatzopoulos, E., Wheeler, J. C., & Vinko, J. 2012**, *Generalized Semi-analytical Models of Supernova Light
Curves*, ApJ 746, 121, [arXiv:1111.5237](https://arxiv.org/abs/1111.5237).
*Used in:* SNIbn-CSM and SNIcn-CSM (redback `csm_interaction`).

(ref-hosseinzadeh2017)=
**Hosseinzadeh, G., et al. 2017**, *Type Ibn Supernovae Show Photometric Homogeneity and Spectral Diversity at
Maximum Light*, ApJ 836, 158, [doi:10.3847/1538-4357/836/2/158](https://doi.org/10.3847/1538-4357/836/2/158).
*Used in:* the peak-brightness range of SNIbn-CSM ({doc}`models/interacting`).

(ref-pessi2025)=
**Pessi, P. J., et al. 2025**, *Sample of hydrogen-rich superluminous supernovae from the Zwicky Transient
Facility*, A&A 695, A142, [doi:10.1051/0004-6361/202452014](https://doi.org/10.1051/0004-6361/202452014).
*Used in:* tuning the SLSN-II-CSM and SLSN-II-Magnetar priors ({doc}`models/luminous_fast`).

(ref-quimby2013)=
**Quimby, R. M., et al. 2013**, *Rates of superluminous supernovae at z ∼ 0.2*, MNRAS 431, 912,
[doi:10.1093/mnras/stt213](https://doi.org/10.1093/mnras/stt213).
*Used in:* the SLSN-II rate ({doc}`models/luminous_fast`).

(ref-perley2022)=
**Perley, D. A., et al. 2022**, *The Type Icn SN 2021csp: Implications for the Origins of the Fastest Supernovae
and the Fates of Wolf-Rayet Stars*, ApJ 927, 180, [doi:10.3847/1538-4357/ac478e](https://doi.org/10.3847/1538-4357/ac478e).
*Used in:* the SNIcn-CSM rate ({doc}`models/interacting`).

(ref-pellegrino2022)=
**Pellegrino, C., et al. 2022**, *The Diverse Properties of Type Icn Supernovae Point to Multiple Progenitor
Channels*, ApJ 938, 73, [doi:10.3847/1538-4357/ac8ff6](https://doi.org/10.3847/1538-4357/ac8ff6).
*Used in:* the SNIcn-CSM ejecta-mass prior ({doc}`models/interacting`).

(ref-pursiainen2018)=
**Pursiainen, M., et al. 2018**, *Rapidly evolving transients in the Dark Energy Survey*, MNRAS 481, 894,
[doi:10.1093/mnras/sty2309](https://doi.org/10.1093/mnras/sty2309).
*Used in:* the FBOT-Magnetar peak range ({doc}`models/luminous_fast`).

(ref-santana2014)=
**Santana, R., Barniol Duran, R., & Kumar, P. 2014**, *Magnetic Fields in Relativistic Collisionless Shocks*,
ApJ 785, 29, [doi:10.1088/0004-637X/785/1/29](https://doi.org/10.1088/0004-637X/785/1/29).
*Used in:* the GRB-Afterglow $\epsilon_B$ prior ({doc}`models/mergers_jets`).

(ref-arnett1982)=
**Arnett, W. D. 1982**, *Type I supernovae. I. Analytic solutions for the early part of the light curve*, ApJ 253,
785 ([ADS](https://ui.adsabs.harvard.edu/abs/1982ApJ...253..785A/abstract)).
*Used in:* the nickel-powered part of SNIb-CSMShock and SNIIb-ShockCooling.

(ref-morag2023)=
**Morag, J., Sapir, N., & Waxman, E. 2023**, *Shock cooling emission from explosions of red supergiants: I. A
numerically calibrated analytic model*, MNRAS 522, 2764, [arXiv:2207.06179](https://arxiv.org/abs/2207.06179).
*Used in:* SNIIb-ShockCooling.

### Weak lensing

(ref-shah2025)=
**Shah, P., Davis, T. M., Vincenzi, M., et al. 2025**, *It is not σ8: constraining the non-linear matter power
spectrum with the Dark Energy Survey Year-5 supernova sample*, MNRAS 537, 3814,
[doi:10.1093/mnras/staf286](https://doi.org/10.1093/mnras/staf286).
*Used in:* the PLANCKCOSMO weak-lensing map ({doc}`simulation`).

(ref-kainulainen2011)=
**Kainulainen, K., & Marra, V. 2011**, *Accurate modeling of weak lensing with the stochastic gravitational
lensing method*, Phys. Rev. D 83, 023009, [doi:10.1103/PhysRevD.83.023009](https://doi.org/10.1103/PhysRevD.83.023009).
*Used in:* the PLANCKCOSMO weak-lensing map ({doc}`simulation`).

### Strong lensing

(ref-oguri2010)=
**Oguri, M., & Marshall, P. J. 2010**, *Gravitationally lensed quasars and supernovae in future wide-field optical
imaging surveys*, MNRAS 405, 2579, [arXiv:1001.2037](https://arxiv.org/abs/1001.2037); and
**Goldstein, D. A., et al. 2019**, *Rates and Properties of Supernovae Strongly Gravitationally Lensed by
Elliptical Galaxies in Time-domain Imaging Surveys*, ApJS 243, 6, [arXiv:1809.10147](https://arxiv.org/abs/1809.10147).
*Used in:* SNIa-Lensed: the targets for the kept objects (quad fraction 0.3, Oguri & Marshall; median
magnification 6 and longest delay 25 days for LSST, Goldstein et al.; `scripts/calibrate_lensing.py`); the
velocity dispersion function in the `lensing` rate option is the one Oguri & Marshall use.

(ref-ashall2021)=
**Ashall, C., et al. 2021**, *Carnegie Supernova Project: The First Homogeneous Sample of
Super-Chandrasekhar-mass/2003fg-like Type Ia Supernovae*, ApJ 922, 205,
[doi:10.3847/1538-4357/ac19ac](https://doi.org/10.3847/1538-4357/ac19ac).
*Used in:* SNIa-03fg peak brightness and decline ({doc}`models/sn_ia`).

(ref-taubenberger2017)=
**Taubenberger, S. 2017**, *The Extremes of Thermonuclear Supernovae*, in Handbook of Supernovae, p. 317,
[ADS 2017hsn..book..317T](https://ui.adsabs.harvard.edu/abs/2017hsn..book..317T).
*Used in:* SNIa-03fg background ({doc}`models/sn_ia`).

(ref-silverman2013)=
**Silverman, J. M., et al. 2013**, *Type Ia Supernovae Strongly Interacting with Their Circumstellar Medium*,
ApJS 207, 3, [ADS 2013ApJS..207....3S](https://ui.adsabs.harvard.edu/abs/2013ApJS..207....3S).
*Used in:* SNIa-CSM model (a diluted SN Ia spectrum plus SN IIn-like emission) ({doc}`models/interacting`).

(ref-sharma2023)=
**Sharma, Y., et al. 2023**, *A Systematic Study of Ia-CSM Supernovae from the ZTF Bright Transient Survey*,
ApJ 948, 52, [doi:10.3847/1538-4357/acbc16](https://doi.org/10.3847/1538-4357/acbc16).
*Used in:* SNIa-CSM tuning (peak, rise, decline, duration), rate and hosts ({doc}`models/interacting`).

(ref-finn1993)=
**Finn, L. S., & Chernoff, D. F. 1993**, *Observing binary inspiral in gravitational radiation: One
interferometer*, Phys. Rev. D 47, 2198, [doi:10.1103/PhysRevD.47.2198](https://doi.org/10.1103/PhysRevD.47.2198).
*Used in:* the GW signal-to-noise model of KN-GW (`elynx.gw`; {doc}`models/mergers_jets`).

(ref-schutz2011)=
**Schutz, B. F. 2011**, *Networks of gravitational wave detectors and three figures of merit*, Class. Quantum
Grav. 28, 125023, [ADS 2011CQGra..28l5023S](https://ui.adsabs.harvard.edu/abs/2011CQGra..28l5023S).
*Used in:* the GW horizon and range (`elynx.gw`; {doc}`models/mergers_jets`).

### Luminous red novae and intermediate-luminosity red transients

(ref-matsumoto2022)=
**Matsumoto, T., & Metzger, B. D. 2022**, *Light-curve Model for Luminous Red Novae and Inferences about the Ejecta
of Stellar Mergers*, ApJ 938, 5, [doi:10.3847/1538-4357/ac6269](https://doi.org/10.3847/1538-4357/ac6269).
*Used in:* the LRN light-curve model (`elynx.models.lrn`) and its parameter ranges ({doc}`models/rare`).

(ref-karambelkar2023)=
**Karambelkar, V. R., et al. 2023**, *Volumetric Rates of Luminous Red Novae and Intermediate-luminosity Red
Transients with the Zwicky Transient Facility*, ApJ 948, 137,
[doi:10.3847/1538-4357/acc2b9](https://doi.org/10.3847/1538-4357/acc2b9).
*Used in:* LRN and ILRT rates, luminosity functions, brightness ranges and hosts ({doc}`models/rare`).

(ref-cai2021)=
**Cai, Y.-Z., et al. 2021**, *Intermediate-luminosity red transients: Spectrophotometric properties and connection
to electron-capture supernova explosions*, A&A 654, A157,
[doi:10.1051/0004-6361/202141078](https://doi.org/10.1051/0004-6361/202141078).
*Used in:* ILRT tuning (peak, rise, decline, late tail, colours, 56Ni mass) ({doc}`models/rare`).

(ref-thompson2009)=
**Thompson, T. A., et al. 2009**, *A New Class of Luminous Transients and a First Census of their Massive Stellar
Progenitors*, ApJ 705, 1364, [doi:10.1088/0004-637X/705/2/1364](https://doi.org/10.1088/0004-637X/705/2/1364).
*Used in:* the ILRT rate cross-check (about 20% of core-collapse SNe) ({doc}`models/rare`).

## Rates

(ref-madau2014)=
**Madau, P., & Dickinson, M. 2014**, *Cosmic Star-Formation History*, ARA&A 52, 415,
[arXiv:1403.0007](https://arxiv.org/abs/1403.0007).
*Used in:* the `md14` rate shape ({doc}`rates`, `elynx.rates`).

(ref-strolger2015)=
**Strolger, L.-G., et al. 2015**, *The Rate of Core Collapse Supernovae to Redshift 2.5 from the CANDELS and CLASH
Supernova Surveys*, ApJ 813, 93, [arXiv:1509.06574](https://arxiv.org/abs/1509.06574).
*Used in:* the `cc_s15` core-collapse rate ({doc}`rates`, `elynx.rates`).

(ref-kochanek2016)=
**Kochanek, C. S. 2016**, *Tidal disruption event demographics*, MNRAS 461, 371,
[arXiv:1601.06787](https://arxiv.org/abs/1601.06787).
*Used in:* the `tde` rate (`elynx.rates`).

(ref-pan2012)=
**Pan, T., Loeb, A., & Kasen, D. 2012**, *Pair-instability supernovae at the epoch of reionization*, MNRAS 423,
2203, [arXiv:1112.2710](https://arxiv.org/abs/1112.2710).
*Used in:* the `pisn_plk12` rate (SNANA's fit to their curve), used by PISN ({doc}`rates`).

(ref-turner1984)=
**Turner, E. L., Ostriker, J. P., & Gott, J. R., III 1984**, *The statistics of gravitational lenses: the
distributions of image angular separations and lens redshifts*, ApJ 284, 1,
[doi:10.1086/162379](https://doi.org/10.1086/162379).
*Used in:* the lensing probability of the `lensing` rate option (SNIa-Lensed; {doc}`rates`).

(ref-choi2007)=
**Choi, Y.-Y., Park, C., & Vogeley, M. S. 2007**, *Internal and Collective Properties of Galaxies in the Sloan
Digital Sky Survey*, ApJ 658, 884, [arXiv:astro-ph/0611607](https://arxiv.org/abs/astro-ph/0611607).
*Used in:* the velocity dispersion function in the lensing probability (SNIa-Lensed; {doc}`rates`).

(ref-das2024)=
**Das, K. K., et al. 2024**, *Probing Presupernova Mass Loss in Double-peaked Type Ibc Supernovae from the Zwicky
Transient Facility*, ApJ 972, 91, [arXiv:2306.04698](https://arxiv.org/abs/2306.04698).
*Used in:* the SNIb-CSMShock rate (3-9% of SNe Ibc) and ejecta-mass prior.

(ref-ayala2025)=
**Ayala, B., et al. 2025**, *Early light curve excess in Type IIb supernovae observed with ATLAS: Qualitative
constraints on progenitor systems*, A&A 701, A128, [arXiv:2503.05909](https://arxiv.org/abs/2503.05909).
*Used in:* the SNIIb-ShockCooling rate (30.5-50% of SNe IIb) and peak range.

(ref-drout2014)=
**Drout, M. R., et al. 2014**, *Rapidly Evolving and Luminous Transients from Pan-STARRS1*, ApJ 794, 23,
[arXiv:1405.3668](https://arxiv.org/abs/1405.3668).
*Used in:* the FBOT-Magnetar rate (4-7% of core-collapse SNe; elynx uses 5.5%).

(ref-ho2023)=
**Ho, A. Y. Q., et al. 2023**, *A Search for Extragalactic Fast Blue Optical Transients in ZTF and the Rate of
AT2018cow-like Transients*, ApJ 949, 120, [arXiv:2105.08811](https://arxiv.org/abs/2105.08811).
*Used in:* the FBOT-Magnetar and LFBOT-Magnetar rates.

(ref-desai2026)=
**Desai, D. D., et al. 2026**, *Supernova Rates and Luminosity Functions from ASAS-SN III: Over a Decade of Type
Ia SNe and Their Subtypes*, [arXiv:2602.00223](https://arxiv.org/abs/2602.00223).
*Used in:* the SNIa-03fg rate, 32 ± 12 per Gpc³ per year (0.12% of SNe Ia) ({doc}`models/sn_ia`).

(ref-dimitriadis2025)=
**Dimitriadis, G., et al. 2025**, *ZTF SN Ia DR2: The diversity and relative rates of the thermonuclear
supernova population*, A&A 694, A10, [arXiv:2409.04200](https://arxiv.org/abs/2409.04200).
*Used in:* the ZTF share of 03fg-like SNe Ia, 0.8 ± 0.2% ({doc}`models/sn_ia`).

(ref-abbott2023)=
**Abbott, R., et al. (LVK) 2023**, *Population of Merging Compact Binaries Inferred Using Gravitational Waves
through GWTC-3*, Phys. Rev. X 13, 011048, [doi:10.1103/PhysRevX.13.011048](https://doi.org/10.1103/PhysRevX.13.011048).
*Used in:* the KN-GW rate, 98 (+260 −85) BNS mergers per Gpc³ per year ({doc}`models/mergers_jets`).

## Host galaxies and dust

(ref-weaver2022)=
**Weaver, J. R., et al. 2022**, *COSMOS2020: A panchromatic view of the Universe to z~10 from two complementary
catalogs*, ApJS 258, 11, [arXiv:2110.13923](https://arxiv.org/abs/2110.13923).
*Used in:* the host-galaxy catalogue ({doc}`data`, `elynx.hosts`).

(ref-laigle2016)=
**Laigle, C., et al. 2016**, *The COSMOS2015 Catalog: Exploring the 1 < z < 6 Universe with Half a Million
Galaxies*, ApJS 224, 24, [arXiv:1604.02350](https://arxiv.org/abs/1604.02350).
*Used in:* the LePhare setup COSMOS2020 kept for its stellar masses, rebuilt for host spectra ({doc}`hosts`).

(ref-bruzual2003)=
**Bruzual, G., & Charlot, S. 2003**, *Stellar population synthesis at the resolution of 2003*, MNRAS 344, 1000,
[arXiv:astro-ph/0309134](https://arxiv.org/abs/astro-ph/0309134).
*Used in:* the BC03 templates of the LePhare host spectra ({doc}`hosts`).

(ref-calzetti2000)=
**Calzetti, D., et al. 2000**, *The Dust Content and Opacity of Actively Star-forming Galaxies*, ApJ 533, 682,
[arXiv:astro-ph/9911459](https://arxiv.org/abs/astro-ph/9911459).
*Used in:* one of the two dust laws of the LePhare host spectra ({doc}`hosts`).

(ref-arnouts2013)=
**Arnouts, S., et al. 2013**, *Encoding of the infrared excess in the NUVrK color diagram for star-forming
galaxies*, A&A 558, A67, [arXiv:1309.0008](https://arxiv.org/abs/1309.0008).
*Used in:* the λ^-0.9 dust law of the LePhare host spectra ({doc}`hosts`).

(ref-ilbert2009)=
**Ilbert, O., et al. 2009**, *COSMOS Photometric Redshifts with 30-Bands for 2-deg²*, ApJ 690, 1236,
[arXiv:0809.2101](https://arxiv.org/abs/0809.2101).
*Used in:* the emission lines of the LePhare host spectra ({doc}`hosts`).

(ref-gagliano2021)=
**Gagliano, A., Narayan, G., Engel, A., Carrasco Kind, M., & LSST Dark Energy Science Collaboration 2021**,
*GHOST: Using Only Host Galaxy Information to Accurately Associate and Distinguish Supernovae*, ApJ 908, 170,
[arXiv:2008.09630](https://arxiv.org/abs/2008.09630).
*Used in:* the GHOST host weights ({doc}`hosts`, `elynx.ghost`).

(ref-blanton2011)=
**Blanton, M. R., Kazin, E., Muna, D., Weaver, B. A., & Price-Whelan, A. 2011**, *Improved Background
Subtraction for the Sloan Digital Sky Survey Images*, AJ 142, 31,
[arXiv:1105.1960](https://arxiv.org/abs/1105.1960). The NASA-Sloan Atlas, v1.0.1 from
[data.sdss.org](https://data.sdss.org/sas/dr17/sdss/atlas/v1/).
*Used in:* the comparison galaxies for the GHOST host weights ({doc}`hosts`).

(ref-brammer2008)=
**Brammer, G. B., van Dokkum, P. G., & Coppi, P. 2008**, *EAZY: A Fast, Public Photometric Redshift Code*,
ApJ 686, 1503, [arXiv:0807.1533](https://arxiv.org/abs/0807.1533). Templates: `corr_sfhz_13` from
[github.com/gbrammer/eazy-photoz](https://github.com/gbrammer/eazy-photoz).
*Used in:* host spectra ({doc}`hosts`, `elynx.hostsed`).

(ref-madau1995)=
**Madau, P. 1995**, *Radiative Transfer in a Clumpy Universe: The Colors of High-Redshift Galaxies*, ApJ 441,
18, [doi:10.1086/175332](https://doi.org/10.1086/175332).
*Used in:* intergalactic absorption of host spectra ({doc}`hosts`, `elynx.hostsed`).

(ref-sullivan2006)=
**Sullivan, M., et al. 2006**, *Rates and Properties of Type Ia Supernovae as a Function of Mass and Star
Formation in Their Host Galaxies*, ApJ 648, 868, [arXiv:astro-ph/0605455](https://arxiv.org/abs/astro-ph/0605455).
*Used in:* the `mass+sfr` host weighting ({doc}`simulation`, `elynx.hosts`).

(ref-lokken2023)=
**Lokken, M., et al. 2023**, *The Simulated Catalogue of Optical Transients and Correlated Hosts (SCOTCH)*,
MNRAS 520, 2887, [arXiv:2206.02815](https://arxiv.org/abs/2206.02815).
*Used in:* the per-class host models: weights, placement and hostless events ({doc}`hosts`, `elynx.hosts`).

(ref-vincenzi2021)=
**Vincenzi, M., et al. 2021**, *The Dark Energy Survey Supernova Program: Modelling selection efficiency and
observed core collapse supernova contamination*, MNRAS 505, 2819,
[arXiv:2012.07180](https://arxiv.org/abs/2012.07180).
*Used in:* the SN Ia stretch–host mass link and the core-collapse host weights, through SCOTCH ({doc}`hosts`).

(ref-french2020)=
**French, K. D., Wevers, T., Law-Smith, J., Graur, O., & Zabludoff, A. I. 2020**, *The Host Galaxies of Tidal
Disruption Events*, Space Science Reviews 216, 32, [arXiv:2003.02863](https://arxiv.org/abs/2003.02863).
*Used in:* checking TDE host weights ({doc}`hosts`).

(ref-french2016)=
**French, K. D., Arcavi, I., & Zabludoff, A. 2016**, *Tidal Disruption Events Prefer Unusual Host Galaxies*,
ApJL 818, L21, [doi:10.3847/2041-8205/818/1/L21](https://doi.org/10.3847/2041-8205/818/1/L21).
*Used in:* the post-starburst host option for TDEs ({doc}`hosts`).

(ref-hammerstein2021)=
**Hammerstein, E., et al. 2021**, *Tidal Disruption Event Hosts Are Green and Centrally Concentrated: Signatures
of a Post-merger System*, ApJL 908, L20, [doi:10.3847/2041-8213/abdcb4](https://doi.org/10.3847/2041-8213/abdcb4).
*Used in:* the green-valley weight for TDE hosts ({doc}`hosts`).

(ref-lawsmith2017)=
**Law-Smith, J., Ramirez-Ruiz, E., Ellison, S. L., & Foley, R. J. 2017**, *Tidal Disruption Event Host Galaxies in
the Context of the Local Galaxy Population*, ApJ 850, 22,
[doi:10.3847/1538-4357/aa94c7](https://doi.org/10.3847/1538-4357/aa94c7).
*Used in:* the green-valley weight for TDE hosts ({doc}`hosts`).

(ref-whitaker2012)=
**Whitaker, K. E., Kriek, M., van Dokkum, P. G., et al. 2012**, *A Large Population of Massive Compact
Post-starburst Galaxies at z > 1*, ApJ 745, 179,
[doi:10.1088/0004-637X/745/2/179](https://doi.org/10.1088/0004-637X/745/2/179).
*Used in:* flagging post-starburst host galaxies from rest-frame U−V and V−J ({doc}`hosts`).

(ref-mannucci2010)=
**Mannucci, F., et al. 2010**, *A fundamental relation between mass, star formation rate and metallicity in
local and high-redshift galaxies*, MNRAS 408, 2115, [arXiv:1005.0006](https://arxiv.org/abs/1005.0006).
*Used in:* host metallicities ({doc}`hosts`, `elynx.hosts`).

(ref-mannucci2011)=
**Mannucci, F., Salvaterra, R., & Campisi, M. A. 2011**, *The metallicity of the long GRB hosts and the
Fundamental Metallicity Relation of low-mass galaxies*, MNRAS 414, 1263,
[arXiv:1011.4506](https://arxiv.org/abs/1011.4506).
*Used in:* host metallicities of low-mass galaxies ({doc}`hosts`, `elynx.hosts`).

(ref-kelly2010)=
**Kelly, P. L., et al. 2010**, *Hubble Residuals of Nearby Type Ia Supernovae Are Correlated with Host Galaxy
Masses*, ApJ 715, 743, [arXiv:0912.0929](https://arxiv.org/abs/0912.0929).
*Used in:* the SN Ia host mass step ({doc}`hosts`).

(ref-sullivan2010)=
**Sullivan, M., et al. 2010**, *The dependence of Type Ia Supernovae luminosities on their host galaxies*,
MNRAS 406, 782, [arXiv:1003.5119](https://arxiv.org/abs/1003.5119).
*Used in:* the SN Ia host mass step ({doc}`hosts`).

(ref-garn2010)=
**Garn, T., & Best, P. N. 2010**, *Predicting dust extinction from the stellar mass of a galaxy*, MNRAS 409,
421, [arXiv:1007.1145](https://arxiv.org/abs/1007.1145).
*Used in:* host dust that grows with host mass ({doc}`hosts`, `elynx.hosts`).

(ref-dejong2019)=
**de Jong, R. S., et al. 2019**, *4MOST: Project overview and information for the First Call for Proposals*, The
Messenger 175, 3, [arXiv:1903.02464](https://arxiv.org/abs/1903.02464).
*Used in:* the 4MOST fibre diameter, 1.45" ({doc}`spectra`).

(ref-frohmaier2025)=
**Frohmaier, C., et al. 2025**, *TiDES: The 4MOST Time Domain Extragalactic Survey*, ApJ 992, 158,
[arXiv:2501.16311](https://arxiv.org/abs/2501.16311).
*Used in:* the TiDES host spec-z selection and live spectra ({doc}`hosts`, {doc}`spectra`, `elynx.specz`,
`elynx.spectra`).

(ref-graham2018)=
**Graham, M. L., et al. 2018**, *Photometric Redshifts with the LSST: Evaluating Survey Observing Strategies*,
AJ 155, 1, [arXiv:1706.09507](https://arxiv.org/abs/1706.09507).
*Used in:* host photo-z errors ({doc}`simulation`, {doc}`data`, `elynx.hosts`).

(ref-mandelbaum2014)=
**Mandelbaum, R., et al. 2014**, *The Third Gravitational Lensing Accuracy Testing (GREAT3) Challenge Handbook*,
ApJS 212, 5, [arXiv:1308.4982](https://arxiv.org/abs/1308.4982); and **Mandelbaum, R., et al. 2012**, *Precision
simulation of ground-based lensing data using observations from space*, MNRAS 420, 1518,
[arXiv:1107.4629](https://arxiv.org/abs/1107.4629).
*Used in:* the GalSim COSMOS galaxy images ({doc}`host_images`, {doc}`data`).

(ref-koekemoer2007)=
**Koekemoer, A. M., et al. 2007**, *The COSMOS Survey: Hubble Space Telescope Advanced Camera for Surveys
Observations and Data Processing*, ApJS 172, 196, [arXiv:astro-ph/0703095](https://arxiv.org/abs/astro-ph/0703095);
and **Scoville, N., et al. 2007**, *The Cosmic Evolution Survey (COSMOS): Overview*, ApJS 172, 1,
[arXiv:astro-ph/0612305](https://arxiv.org/abs/astro-ph/0612305).
*Used in:* the HST images behind the host pictures ({doc}`host_images`).

(ref-rowe2015)=
**Rowe, B. T. P., et al. 2015**, *GalSim: The modular galaxy image simulation toolkit*, Astronomy and Computing
10, 121, [arXiv:1407.7676](https://arxiv.org/abs/1407.7676).
*Used in:* host images (`elynx.host_images`).

(ref-schlegel1998)=
**Schlegel, D. J., Finkbeiner, D. P., & Davis, M. 1998**, *Maps of Dust Infrared Emission for Use in Estimation of
Reddening and Cosmic Microwave Background Radiation Foregrounds*, ApJ 500, 525,
[arXiv:astro-ph/9710327](https://arxiv.org/abs/astro-ph/9710327).
*Used in:* Milky Way E(B-V) (SFD98; {doc}`simulation`, {doc}`output_format`, `elynx.hosts`).

(ref-schlafly2011)=
**Schlafly, E. F., & Finkbeiner, D. P. 2011**, *Measuring Reddening with Sloan Digital Sky Survey Stellar Spectra
and Recalibrating SFD*, ApJ 737, 103, [arXiv:1012.4804](https://arxiv.org/abs/1012.4804).
*Used in:* the 0.86 rescaling of SFD98 (`elynx.hosts`).

(ref-cardelli1989)=
**Cardelli, J. A., Clayton, G. C., & Mathis, J. S. 1989**, *The Relationship between Infrared, Optical, and
Ultraviolet Extinction*, ApJ 345, 245, [doi:10.1086/167900](https://doi.org/10.1086/167900).
*Used in:* the host-galaxy dust law (CCM89; {doc}`models/shared`).

(ref-fitzpatrick1999)=
**Fitzpatrick, E. L. 1999**, *Correcting for the Effects of Interstellar Extinction*, PASP 111, 63,
[arXiv:astro-ph/9809387](https://arxiv.org/abs/astro-ph/9809387).
*Used in:* the Milky Way dust law (F99; {doc}`models/shared`).

(ref-green2018)=
**Green, G. M. 2018**, *dustmaps: A Python interface for maps of interstellar dust*, JOSS 3, 695,
[doi:10.21105/joss.00695](https://doi.org/10.21105/joss.00695).
*Used in:* reading the SFD98 map (`elynx.hosts`).

## Software

(ref-sncosmo)=
**Barbary, K., et al.**, *sncosmo*, [doi:10.5281/zenodo.592747](https://doi.org/10.5281/zenodo.592747).
*Used in:* SALT2/SALT3, Hsiao and Nugent models, ZTF and PS1 filters.

(ref-astropy)=
**Astropy Collaboration 2013, 2018, 2022**, A&A 558, A33 ([arXiv:1307.6212](https://arxiv.org/abs/1307.6212));
AJ 156, 123 ([arXiv:1801.02634](https://arxiv.org/abs/1801.02634)); ApJ 935, 167
([arXiv:2206.14220](https://arxiv.org/abs/2206.14220)).
*Used in:* cosmology, units, FITS files.

(ref-numpy)=
**Harris, C. R., et al. 2020**, *Array programming with NumPy*, Nature 585, 357,
[arXiv:2006.10256](https://arxiv.org/abs/2006.10256).

(ref-scipy)=
**Virtanen, P., et al. 2020**, *SciPy 1.0: fundamental algorithms for scientific computing in Python*, Nature
Methods 17, 261, [arXiv:1907.10121](https://arxiv.org/abs/1907.10121).

(ref-pandas)=
**McKinney, W. 2010**, *Data Structures for Statistical Computing in Python*, Proc. 9th Python in Science
Conference, 56, [doi:10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a); and
**The pandas development team**, *pandas*, [doi:10.5281/zenodo.3509134](https://doi.org/10.5281/zenodo.3509134).

(ref-matplotlib)=
**Hunter, J. D. 2007**, *Matplotlib: A 2D Graphics Environment*, Computing in Science & Engineering 9, 90,
[doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55).
*Used in:* `elynx.plotting`.

(ref-pytorch)=
**Paszke, A., et al. 2019**, *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 32,
[arXiv:1912.01703](https://arxiv.org/abs/1912.01703).
*Used in:* `elynx_data` loaders ({doc}`training_data`).

Software with no paper to cite: [Apache Arrow / pyarrow](https://arrow.apache.org/) (Parquet files),
[safetensors](https://github.com/huggingface/safetensors) (`elynx_data` exports),
[PyYAML](https://pyyaml.org/) (settings), [Typer](https://typer.tiangolo.com/) (command line),
[Sphinx](https://www.sphinx-doc.org/) and [MyST](https://myst-parser.readthedocs.io/) (these docs),
[ruff](https://docs.astral.sh/ruff/) and [mypy](https://mypy-lang.org/) (code checks),
[dozynki](https://github.com/jkarcheski/dozynki) (vetting tool that `elynx export-dozynki` writes for; {doc}`sharing`).

(how-to-cite)=
## How to cite

elynx has no paper of its own yet. If you use elynx data or code in published work, please cite:

* the simulation tools: LightCurveLynx ([Dai et al. 2026](#ref-dai2026) and Kubica et al.), SNANA
  ([Kessler et al. 2009](#ref-kessler2009)) and PLAsTiCC ([Kessler et al. 2019](#ref-kessler2019)), and
  mention ELAsTiCC;
* the model papers of the classes you use (see the sections above, and {doc}`classes`);
* the survey papers of the surveys you use;
* COSMOS2020 ([Weaver et al. 2022](#ref-weaver2022)) if you use host-galaxy properties, and the image sources if
  you use host images;
* this repository, [github.com/Rodot-/elynx](https://github.com/Rodot-/elynx), with the version (`ELYNXVER`) and
  git commit (`ELYNXGIT`) stored in each dataset.
