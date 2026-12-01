# planning_dynamics

Do RNNs trained to plan hold their plan in plan-specific attractors, or in a fixed point that only exists while reward input is on? This repo trains vanilla RNNs on the reward-landscape planning task of Jensen et al. (2026) under two conditions — reward input during **planning only** vs **continual** — and analyses their fixed points.

The model, task and handcrafted spacetime attractor are ported from [pysta](https://github.com/KrisJensen/pysta) (MIT; see `NOTICE.md`). On CPU the port reproduces pysta bit-for-bit (`tests/test_port_matches_pysta.py`).

- Plan and decisions: [`docs/PLAN.md`](docs/PLAN.md)
- Training on the Kempner cluster: [`docs/SLURM_GUIDE.md`](docs/SLURM_GUIDE.md)

## Setup
```bash
conda env create -f environment.yml     # env "plandyn", installs this package in editable mode (mamba works too)
conda activate plandyn
python -m pytest                         # ~1 min; the pysta comparison runs if ../pysta exists
```

## Train one network
```bash
python -m plandyn.train --condition planning_only --seed 31        # full run (200k batches, ~2 days on 2 CPUs)
python -m plandyn.train --condition continual --seed 31 --num_epochs 50 --Nrec 100 --batch_size 20   # quick local test
```
Conditions (`src/plandyn/config.py`):

| `--condition` | Reward input | Network iterations per step |
|---|---|---|
| `planning_only` | planning phase only (zero during execution) | 10 |
| `continual` | planning and execution (relative in time) | 10 |
| `continual_jitter` | as `continual` | 9–11, sampled each step (as in the paper) |

Everything else uses pysta's defaults: 4×4 maze (one fixed maze per network, chosen by the seed, so the same seed gives the same maze in every condition), 5–7 planning steps, 6 actions, N = 800 ReLU units, τ = 5, recurrent noise 10⁻³, input noise 10⁻³, 200,000 batches of 200.

Outputs go to `$PLANDYN_DATA/models/<run_name>/seed<k>/` (default `results/models/...`, git-ignored):

| File | Contents |
|---|---|
| `final.pt`, `best.pt`, `snapshots/epXXXXXX.pt` | weights + kwargs + the training maze |
| `ckpt_latest.pt` | resume checkpoint (also optimizer and RNG state) |
| `train_log.csv` | loss/accuracy every 200 batches |
| `config.json` | all arguments, git commit, host, SLURM job |

Rerunning the same command resumes where it stopped; passing a larger `--num_epochs` extends a finished run. Both are exact.

## Load a trained network
```python
import plandyn
rnn, env, ckpt = plandyn.load_model("results/models/planning_only/seed31/final.pt", batch_size=50)
rnn.store_all_activity = True
loss = rnn.forward(store=True)       # rnn.store / rnn.all_acts hold the activity
```

## Layout
```
src/plandyn/   envs, agents (VanillaRNN, SpaceTimeAttractor, DPAgent), config, train, checkpoint, paths, utils, plot_utils
slurm/         train.sbatch (kempner_cpu), train_gpu.sbatch (fallback), make_jobs.py, jobs/*.txt
tests/         port regression vs pysta, training/resume, envs, agents
scripts/       analysis entry points (next stage)
docs/          PLAN.md, SLURM_GUIDE.md
```
