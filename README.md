# planning_dynamics
Code for reproducing the analyses from my final project report titled "Dynamical solutions to sequence planning in task trained RNNs". This project was completed for the Harvard Physics 240: Biological and Artificial Intelligence course in the Fall 2026 semester.

The trained networks are included (`results/models/<condition>/seed<k>/final.pt`), so the analyses can be rerun without training. They can be trained by running: `python -m plandyn.train --condition <planning_only|continual|continual_jitter> --seed <31-35>` (or see `slurm/` for training on a cluster CPU).

```
# create the environment and install this package
conda env create -f environment.yml
conda activate plandyn

# run every analysis for every model (saved in results/analysis/)
# this will take a while as it includes running the networks for many trials, and training different decoders
python scripts/analyse.py

# measure the speed of the dynamics within a step (used in notebook 3)
python scripts/clock_check.py results/models/*/seed3*/final.pt > results/analysis/clock_check.jsonl

# make the figures (results/figures/notebooks/) and videos (results/animations/)
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
