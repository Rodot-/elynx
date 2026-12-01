# Surveys

Each survey is a {class}`elynx.surveys.base.SurveySetup`: a LightCurveLynx `ObsTable`
(pointings and per-visit noise columns), a `PassbandGroup` and a noise model.  The first survey
in the `surveys` list is the *reference survey* whose MJDs define the common time axis.

## Time shifting

Rubin, ZTF, PS1 and Roman observe(d) in different years.  For every object, the peak/reference
time `t0` is drawn uniformly inside the reference survey's time range.  For every other survey
an independent native time `t0_s` is drawn uniformly within that survey's own time range and the
object is observed with that survey's real (or synthetic) pointings around `t0_s`.  The shift
`SIM_TSHIFT_<S> = t0_s - t0` is stored in the HEAD table, and every PHOT row stores both the
common `MJD` and the survey's native `MJD_NATIVE`.  With `time_shift: fixed` a single offset per
survey is used instead.

## Sky positions

Positions are drawn uniformly on the sphere within `sky.dec_min < dec < sky.dec_max`
(default -32 to +15 deg, the joint Rubin/ZTF/PS1 footprint) and are kept only if every
*spatial* survey covers them with at least `min_visits` pointings over its lifetime.
*Location-free* surveys (Roman HLTDS, PS1-MDS) ignore position: their small fields are
re-centred on each object.

## Rubin (LSST)

* OpSim `baseline_v5.3.7_10yrs` (1.81 million visits, 2026-2036), LightCurveLynx `OpSim`.
* Noise: LightCurveLynx Poisson model using OpSim seeing, sky brightness, airmass-dependent
  zero points and exposure times.
* Filters `u g r i z y` (LSST throughputs).

## ZTF

* Real public observation log from IRSA (`ztf_current_meta_sci`), aggregated to one row per
  exposure (field centre, filter, MJD, exposure time, mean 5-sigma limiting magnitude, seeing),
  2019-01-01 to 2022-01-01.  Field radius 3.87 deg.
* Noise: {class}`elynx.surveys.base.MaglimObsTable` derives sky background so that a point
  source at each exposure's limiting magnitude has S/N = 5 (Poisson model, gain-corrected
  instrumental zero points).
* Filters `g r i` (sncosmo `ztfg/r/i`).

## Pan-STARRS1 (synthetic)

Frame-level PS1 metadata is not public through the PS1 DR2 TAP service, so the cadence is
estimated from published survey statistics (Chambers et al. 2016):

* **3pi** (default): May 2010 - Mar 2014, dec > -30, quasi-uniform field grid (2.65 deg spacing,
  1.5 deg radius); fields observed within +-75 d of opposition; ~1.7 TTI pairs (2 exposures
  15 min apart) per filter per year; single-exposure depths g,r,i,z,y = 22.0, 21.8, 21.5, 20.9,
  19.7 (scatter 0.25 mag); exposure times 43/40/45/30/30 s.
* **mds** (`--ps1-mode mds`): location-free Medium Deep cadence, nightly g+r / i / z rotation with
  y near full moon, ~23.3 mag nightly depth, 180-day seasons.
* Filters `g r i z y` (sncosmo `ps1::*`).

## Roman (synthetic HLTDS)

* Reference High Latitude Time Domain Survey (Rose et al. 2021): 2 years from 2027-01-01, 5-day
  cadence, 5% missed visits.
* Wide tier (19 deg^2): F062 (160 s), F087, F106, F129 (100 s); deep tier (4.2 deg^2): F106,
  F129, F158 (300 s), F184 (900 s).  Each object is assigned a tier with probability proportional
  to area.
* Noise: LightCurveLynx Roman model (zodiacal + thermal background, zero points and PSF areas
  from the public Roman technical information, MultiAccum read noise of Rose et al. 2025).
