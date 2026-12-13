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

## Notebooks

- `1_training_behaviour.ipynb`: loss and accuracy over training; task accuracy in each condition, against chance; accuracy against the number of iterations per step and the number of planning steps.
- `2_planning.ipynb`: the end of planning, with the reward held on or removed: trajectories, plan decoding over time, planning horizon, distance between trials from the same start location, fixed points and their Jacobian eigenvalues, and the working-memory rhythm's period.
- `3_execution.ipynb`: the trial as trained: trajectories, speed, spread, plan decoding, readout accuracy, and the dynamics within a step.
- `4_perturbations.ipynb`: pushing the end-of-planning state towards another trial's, with the reward held on (does it return?) and then executing (whose path does the agent take?); return time against the Jacobian's prediction; a new reward input.
- `5_videos.ipynb`: videos of the trajectories of all models (reward on, reward off, execution), and of the working-memory network with the reward removed for a long time.
