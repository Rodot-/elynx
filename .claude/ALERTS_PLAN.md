# Plan: ELAsTiCC-style alerts and DIA tables (issue #35)

Status: plan only (2026-12-19), waiting for the user's answers in the draft PR.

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
