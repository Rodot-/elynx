# Spectra and a realistic spec-z selection (issue #37)

## Now
- No spectra. Host spec-z: `hosts.specz` = host r < 22.5 and a 50% coin flip (simulate.py), with optional scatter
  and outliers. Same rule everywhere on the sky, for every object.
- ELAsTiCC used SNANA files `PLASTICC_ORIGINAL_zHOST_4MOST_WFD.DAT` / `_DDF.DAT` (from LSST DESC's SNANA_LSST_ROOT,
  not public as far as I can find: not in the public SNDATA_ROOT, not on GitHub).

## Sources
- TiDES: Frohmaier et al. 2025 (arXiv:2501.16311); Swann et al. 2019 (4MOST survey 10). 4MOST LRS R~6500,
  3700-9500 A; "within a 1-hour observation ... redshifts of r=22.5 mag galaxies"; live spectra "<3-4 days
  post-detection"; typical exposure 2700 s, 1 h max per visit. Checked in the PDF text (Sec. 3.5, Eq. 2, Fig. 5):
  live limit <= 22.5 mag in any of griz, trigger >5 sigma in >=3 bands over >=2 nights, queue 4 days (+4 per new
  detection < 22.5); success sigmoid m50 = 21.7 (S/N_15A >= 5) / 22.3 (>= 3), tau = 0.2; hosts r <= 24 after the
  transient faded (rise and decline in >=2 bands, then >=50 days undetected).
- SNANA's public 4MOST spectrograph table (SNDATA_ROOT `spectrograph_tables/4MOST_SPECTROGRAPH.DAT`, Kessler
  2025): 287 bins of 15 A, 3900-8205 A, R=5000, S/N at r=18 and 22 for 1200/3600/7200 s. LightCurveLynx reads it
  (`PoissonSpectrographNoiseModel`, `Spectrograph.from_snana_file`).

## Plan (questions in the PR)
### Part 1: spec-z selection (small; first PR)
- New `hosts.specz.model: tides` (default stays `simple`, so existing run files give the same results):
  - redshift from a live spectrum when the object got one (part 2), else
  - host spec-z if the host has r <= 24, the object passes the TiDES-Hosts rule (rise and decline in >= 2 bands,
    then >= 50 days undetected) and is in the 4MOST footprint, with a success chance vs host r mag (a sigmoid; its
    numbers are a question).
- TRAIN_04 run file: on.
### Part 2: classification spectra (second PR)
- Run option `spectra:` (off by default): 4MOST LRS spectra of objects passing TiDES-Live selection, one per
  object, at the first 4MOST visit after selection (a few days), 2700 s, noise from the SNANA table through
  LightCurveLynx. Host light in the fibre added (the host spectrum and profile at the object's offset).
- Output: `parquet/*_SPEC.parquet` (SNID, MJD, EXPTIME, FLUX, FLUXERR, SIM_FLUX_TRUE, SIM_FLUX_HOST per bin; wave
  bins in metadata), HEAD `SIM_SPEC_MJD`, `SIM_SPEC_SNR15`. About 3.4 KB per spectrum.
- `elynx add-spectra` for existing datasets (TRAIN_03_dev), reusing add-survey's way of re-making each object.

## Part 2 plan (PR #136; questions in the PR)
- Live selection (TiDES Sec. 3.5, checked in the PDF): LSST griz, > 5 sigma in >= 3 bands over >= 2 nights, and an
  observation <= 22.5 mag; queue 4 days from then, +4 days for each later LSST griz observation <= 22.5 mag.
  Same 4MOST footprint as part 1.
- When 4MOST looks: not in the paper (no revisit rate). Proposal: random 4MOST visits of the object's field with a
  mean gap `visit_gap_days`; the first visit inside the queue takes the spectrum. TiDES Fig. 7: SNe Ia mostly
  picked before peak, spectra most often ~1 week after peak; one spectrum per object, never stacked (Sec. 4.1).
- Spectrum: `ModelSpec.sed` (model.evaluate_sed at the Spectrograph query wavelengths; lensed images summed like
  `flux`), `Spectrograph.from_snana_file(4MOST_SPECTROGRAPH.DAT)`, `.evaluate`, noise from
  `PoissonSpectrographNoiseModel` at 2700 s (TiDES Fig. 3: 2700 s, seeing 0.8", airmass 1.4, grey time).
- Host light in the fibre (Rodot-: yes): host spectrum (hostsed) x (share of the host's light inside a 1.45"
  fibre at the transient's position, seeing 0.8") / (share of a point source's light inside it), so the SNANA
  table, made for point sources, sees a point-source-equivalent flux. Fibre size from de Jong et al. 2019 (to check).
- Quality: S/N per 15 A over 4500-8000 A observer frame (TiDES Sec. 4.2): `SPEC_SNR15`; >= 5 = classifiable.
- Output: `parquet/*_SPEC.parquet` (SNID, MJD, EXPTIME, FLUX, FLUXERR, SIM_FLUX_TRUE, SIM_FLUX_HOST as arrays,
  erg/s/cm^2/A; bin edges in the file metadata); HEAD `SPEC_MJD`, `SPEC_SNR15`, `SIM_SPEC_PHASE`,
  `SIM_SPEC_QUEUED`. Off by default (`spectra:` run setting).

## Decisions (Rodot-, PR #134, 2026-12-20)
- ELAsTiCC's NERSC files: not available now; issue #135 to collect them later. Go ahead without them.
- Host spec-z success: sigmoid eps(r) = 1/(1+exp((r-23.5)/0.3)), cut at r = 24.
- Footprint: Dec < +5 deg and |b| > 15 deg.
- Host light in the fibre: yes. Keep every spectrum with its S/N. Two PRs: spec-z first.

## Done
- Part 1 (PR #134): `hosts.specz.model: tides` (`src/elynx/specz.py`), `SIM_SPECZ_SELECTED`; training run file on.
  Applied to TRAIN_03_dev's stored objects (babybunny, 2026-12-20): in footprint 77.5%, passing the light-curve rule
  13.1%, expected spec-z 10.2% (simple rule as stored: 31.3%). Fast classes rarely pass (kilonovae 1-2%,
  FBOT 2%); SLSNe and PISN pass most often (27-31%) but many hosts are fainter than r = 24 (spec-z 8-19%).
- Part 2 (PR #136): `spectra:` run setting and `elynx add-spectra` (`src/elynx/spectra.py`), 4MOST through
  LightCurveLynx's Spectrograph and SNANA's table; `*_SPEC.parquet`. Decisions (Rodot-, PR #136): all six
  suggestions, plus question 7 (2026-12-20): `queue_extend: add` by default (TiDES wording; SN Ia spectra at a median
  +4.9 d vs +0.7 d with `renew`, closer to their Fig. 7).
  TRAIN_03_dev (babybunny, 2026-12-20, default settings): 4,572 queued (16%), 2,336 spectra (8.2%), 1,791
  classifiable; 295 s, 2 jobs, peak 4.9 GB after reading only LSST griz PHOT rows (the full read of SLSN-I's 532 MB
  PHOT hit the 7 GB cap). Copied to the NVMe copy.
