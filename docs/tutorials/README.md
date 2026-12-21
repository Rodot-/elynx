# docs/tutorials

The tutorial notebooks, shown in the docs under "Tutorials" (`index.md`). They are stored with their outputs; the docs
build doesn't run them. `tests/test_tutorials.py` (slow) runs them all in a temporary output folder.

| Notebook | What it shows |
|---|---|
| `01_first_dataset.ipynb` | make a small dataset (makes `$ELYNX_OUTPUT_DIR/ELYNX_TUTORIAL`), the files, one light curve |
| `02_observations_and_noise.ipynb` | filters, depth, errors, the noise check, detection |
| `03_training_data.ipynb` | `elynx_data`: catalog, split, export, batches, a tiny classifier |
| `04_hiding_points_and_views.ipynb` | transforms that hide points, augmentations, views |
| `05_madeup_surveys.ipynb` | `elynx make-surveys` and `elynx add-survey` on the tutorial dataset |
| `06_host_images.ipynb` | `elynx add-host-images` on the tutorial dataset; survey images, split by picture, the image loader (needs the GalSim sample) |
| `07_dashboard.md` | the dashboard (`elynx ui`) on the tutorial dataset; a page, not a notebook: its steps are the browser tests' (`packages/elynx_interactive/tests/browser`) |
| `08_benchmark_pages.md` | benchmark results (`elynx ui -b`) in the dashboard; a page, not a notebook: its steps are the browser test `test_benchmarks_page` |
| `09_runs_page.md` | following a run on the dashboard's Runs page; a page, not a notebook: its steps are the browser test `test_runs_page` |
| `10_new_run.md` | making a run file and starting it on the dashboard's New run page; a page, not a notebook: its steps are the browser tests `test_builder_page` and `test_run_buttons` |
| `11_assistants.md` | connecting an assistant to the dashboard and ticking one permission on the Settings page; a page, not a notebook: its steps are the browser test `test_settings_and_assistants` and `test_agents.py` |

To change a notebook, edit it, then run all six in order on a fresh output folder and save them with their outputs.
In the saved outputs, replace the project folder with `<project>`: a test fails if a home or media folder appears.
