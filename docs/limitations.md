# Limitations and deviations from ELAsTiCC

* **Public inputs only.**  ELAsTiCC's NERSC-only inputs are replaced: cosmoDC2 HOSTLIB -> COSMOS2020
  hosts; LSST `baseline_v2.0` SIMLIB -> OpSim `baseline_v5.3.7`; KN_B19 uses the public POSSIS
  2019 grid instead of ELAsTiCC's BNS-M2-2COMP grid.
* **PS1 and Roman cadences are synthetic** (statistically realistic, not real pointing logs).
* **Time shifting** makes the four surveys observe each object simultaneously in the simulation even
  though they operate in different years.
* **Redshifts** are uniform in [0, z_max] rather than following volumetric rates; the redshift
  distribution of *triggered* objects is therefore not uniform.
* **Host light** is not added to the photometry (difference imaging, as in ELAsTiCC).
* **Saturation** uses LightCurveLynx defaults (LSST, ZTF) and 13.5 mag for PS1.
* **SALT3 late times** use a 0.025 mag/day linear decline instead of SNANA's 2-exponential model.
* **WV07 host extinction** is approximated (exponential tau=0.334 + Gaussian core).
* **Rubin AVRO alerts, DIA source/forced-source schema and the non-transient classes** are not
  produced (the class/model design supports adding LCLIB-based variable classes later).
* **Roman noise** follows LightCurveLynx's implementation of Rose et al. (2025).
