# src/elynx

| Module | Purpose |
|---|---|
| `__init__.py` | project paths; redirects library caches into `data/cache` |
| `config.py` | YAML config loading/merging, class & survey config lookup |
| `surveys/` | survey builders (Rubin OpSim, ZTF log, synthetic PS1, synthetic Roman HLTDS) |
| `models/` | SED library loading and LightCurveLynx model factories per class |
| `hosts.py` | COSMOS2020 host galaxies, photo-z, SFD Milky Way dust |
| `simulate.py` | per-object multi-survey simulation driver (time shifts, noise, trigger, truth grid) |
| `zmax.py` | a-priori detectability redshift limit per class |
| `io.py` | SNANA FITS / Parquet / DUMP / README writers; `output_format.txt` column reference |
| `pipeline.py` | config -> surveys -> classes -> files |
| `cli.py` | `elynx` command-line interface |
| `plotting.py` | quick-look light-curve plots |
