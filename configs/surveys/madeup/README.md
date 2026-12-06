# configs/surveys/madeup
Made-up surveys (`builder: custom`), one YAML file each. See docs/madeup_surveys.md.
- `examples/`: two hand-written surveys.
- `<set>/`: surveys drawn by `elynx make-surveys` (with `recipe.yaml`, `rejected.txt` and `cards/`).
- `A/`: set A, 40 surveys (`elynx make-surveys --n 40 --seed 1`), added to ELYNX_TRAIN_03.
Use a survey by its name under `configs/surveys`, e.g. `madeup/examples/ground_4m` or `madeup/A/MUA001`.
