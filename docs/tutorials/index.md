# Tutorials

Jupyter notebooks that walk through elynx step by step, with diagrams and plots. Run them in order: tutorial 1 makes a
small dataset (300 objects, about 3 minutes) that the others use. They need the input data (see {doc}`../data`) and
write to the folder in `ELYNX_OUTPUT_DIR`.

```bash
conda activate ./env
jupyter lab docs/tutorials        # or open them in VS Code
```

JupyterLab is not part of the environment; install it with `conda install -c conda-forge jupyterlab` if you want it.
The pages below show the notebooks with the outputs of a run on 2026-12-08 (tutorial 6: 2026-12-09). Tutorial 6
also needs the GalSim COSMOS sample (6 GB). Tutorials 7 to 11 are pages to follow in the browser, not notebooks.

```{toctree}
:maxdepth: 1

01_first_dataset
02_observations_and_noise
03_training_data
04_hiding_points_and_views
05_madeup_surveys
06_host_images
07_dashboard
08_benchmark_pages
09_runs_page
10_new_run
11_assistants
```
