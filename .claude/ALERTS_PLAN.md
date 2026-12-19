# Plan: ELAsTiCC-style alerts and DIA tables (issue #35)

Status: implemented (2026-12-19), PR #132.

## Inputs checked
- Schema: LSSTDESC/elasticc `alert_schema/elasticc.v0_9_1.{alert,diaSource,diaForcedSource,diaObject}.avsc`.
  alert = alertId, diaSource, prvDiaSources (array or null), prvDiaForcedSources (array or null), diaObject.
  diaSource: ids, midPointTai, filterName, ra, decl, psFlux, psFluxErr, snr. diaForcedSource: the same without
  ra/decl/snr. diaObject: ra/decl, mwebv(_err), z_final(_err), hostgal_* and hostgal2_* (all nullable).
- The schema files don't state the flux unit.
- fastavro 1.14.0 is on conda-forge; the dry run installs only it.
- TRAIN_03_dev: SNIDs unique across all 28,554 objects; 325,478 LSST detections (= alerts); 3,964,553 LSST
  observations; one object has 36,243 LSST observations (deep-drilling field).

## Proposal
- New command `elynx alerts DATASET --out DIR` (elynx_data or elynx; Parquet in, nothing in the dataset changed).
- DIA tables (Parquet): DiaObject (one row per object), DiaSource (every LSST detection, PHOTFLAG & 4096),
  DiaForcedSource (every LSST observation). Truth (class, gentype, redshift, peak) in a separate table, as in
  ELAsTiCC.
- Alerts (Avro, ELAsTiCC v0_9_1 schema, deflate): one per LSST detection, written one file per night.
  prvDiaSources / prvDiaForcedSources: the object's earlier LSST detections / observations in the 365 days before
  the alert (LSST's planned 12 months of history).
- Mapping: diaObjectId = SNID; diaSourceId = diaForcedSourceId = SNID * 100000 + index of the observation in the
  object's LSST rows; alertId = diaSourceId; midPointTai = MJD; filterName = LSST band; psFlux/psFluxErr from
  FLUXCAL/FLUXCALERR (unit: question 1); snr = FLUXCAL/FLUXCALERR; z_final = REDSHIFT_FINAL; hostgal_* from
  HOSTGAL_*; fields elynx doesn't have (ellipticity, sqradius, photo-z quantiles, second host) left null.

## Decisions (user, PR #132, 2026-12-19)
Yes to all five suggestions: FLUXCAL by default with an nJy option; LSST only for now; 365 days of history; install
fastavro from conda-forge (done on both machines, 1.14.0); command in elynx_data (`elynx_data.alerts`, CLI
`elynx alerts` in src/elynx/cli.py).

## Done
- Schema written in code (ELAsTiCC repo has no license); expanded canonical form equals ELAsTiCC's files
  (CRC-64-AVRO 5919ec744b503370, pinned in tests/test_alerts.py). ELAsTiCC host ra/dec are float, not double.
- Alerts appended per shard to alerts/<night>.avro, then each night file re-sorted by (midPointTai, alertId).
  Point records built once per shard and shared between alerts (list slices).
- TRAIN_03_dev on babybunny (2 cores, 7 GB scope): 1:01:09, peak RSS 4.1 GB; 28,554 objects, 325,478 alerts,
  2,586 nights, 64,740,667 + 150,447,639 history points (matches the pre-count); alerts 3.4 GB (largest night
  89 MB), tables 126 MB. Real alerts read back with ELAsTiCC's own schema files (SNIa-SALT3 trial).

