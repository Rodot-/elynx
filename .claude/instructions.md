# Instructions for Claude Agent on the project.

## Rules:
    * You may not create and edit files outside of this folder (unless configuring the python environment, see below).
    * You can use the command `neofetch` to output system information.  Use this to contrain system utilization to avoid using more than half of the system RAM, half of the CPU Cores, half of GPU VRAM, and less than 50 GB of storage space.
    * You may edit, create, and run files/folders/scripts in the main project directory: /home/rodot/Documents/Research/Simulations/LightCurves
    * Place all downloaded data files in a subdirectory of the main project folders called `data`.  The organization of this folder is up to you, but it should be easily parsable by a human.
    * All created subdirectories require a README.md file that must be kep up to date with changes to the folder.
    * You may use this subdirectory: .claude, to place notes and context on project progress for yourself.

## Python Environment
    * `conda` is installed on this system.  For this project, you may create a new conda environment.  
    * You may utilize existing python environments but you may not edit or update existing python environments.
    * you may use `conda-forge` and `default` as a conda channels but not others
    * You may use pip within a python environment you have created as long as it does not interfere with existing python environments on the system.  Pip should only be used when a package is not available or able to be configured through conda.
    * You may only create at most 1 python environment for this project.

## Task:
    * The goal of this project is to create a dataset similar to the dataset of the ELASTICC challenge: `https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/`
    * You may search online for information about this dataset.
    * You may install libraries or code that are directly neccessary to recreate this dataset (such as the data from zenodo or the SNANA library), you may ask me to help you with downloading data.
    * You are to use LightCurveLynx for this project: `https://lightcurvelynx.readthedocs.io/en/latest/`
    * All final data products should be organized the as close to same way that the original ELASTiCC dataset is organized as possible with modification only allowed up to limitations of LightCurveLynx and data availability
    * When downloading data, be sure to take care in not overloading server infrastructure
    * When generating the data, additional features must be included (see below)
    * Along with the data products, this project should include a series of scripts with easy-to-use user interfaces for further configuration of the generated datasets (e.g. generate 400 Type Ia light curves with the Rubin filters between redshift 0.1 and 0.5)
    * There should be an option to include pre-first and post-last detection observations over a given time range for transients.
    * This project should focus on generating data for the transient classes primarily but allow for the option of generating data for other classes in the future.
    * You may incorporate additional simulations for the various classes in addition to the simulations used in ELASTiCC as long as they are supported by the LightCurveLynx library
    * This project should include unit tests and git version control.  Do not create a remote repository, this will be up to me to decide.
    * Include a Docs folder with project documentation and generate a ReadTheDocs style webpage for it.


## New dataset features
    * The redshift range of the data should be uniformly sampled from 0.0 to 4.0
    * For each object, simulated observations should be generated for Rubin observatory, ZTF, PanSTARRS, and Roman with appropriate simulated cadences and noise properties
    * For each light curve, the original true simulated model fluxes should  be provided
    * Along with the true simulated fluxes, the true simulated fluxes sampled on a half-day cadence over the duration of the light curve should be provided.

