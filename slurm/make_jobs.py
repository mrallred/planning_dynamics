"""Write the job tables in slurm/jobs/ (one network per line).  python slurm/make_jobs.py

Sets (see docs/PLAN.md section 4):
  pilot.txt           1 short planning-only run (2,000 batches), used to time 2/4/8 cores
  core.txt            Set A (planning_only) + Set B (continual, fixed 10 iterations), seeds 31-35
  control_jitter.txt  Set C (continual, 9-11 iterations as in Jensen et al.), seeds 31-35
  changing_maze.txt   Set D (optional): both main conditions with a new maze every trial
Same seed = same maze across conditions (fixed-maze sets).
"""
from pathlib import Path

SEEDS = [31, 32, 33, 34, 35]
JOBS = Path(__file__).resolve().parent / "jobs"

tables = {
    "pilot.txt": ["--condition planning_only --seed 31 --num_epochs 2000 --snapshot_freq 1000"],
    "core.txt": [f"--condition {c} --seed {s}" for c in ["planning_only", "continual"] for s in SEEDS],
    "control_jitter.txt": [f"--condition continual_jitter --seed {s}" for s in SEEDS],
    "changing_maze.txt": [f"--condition {c} --seed {s} --changing_trial_maze 1 --num_epochs 250000 --run_name {c}_changing_maze"
                          for c in ["planning_only", "continual"] for s in SEEDS[:3]],
}

if __name__ == "__main__":
    JOBS.mkdir(exist_ok=True)
    for name, lines in tables.items():
        (JOBS / name).write_text("\n".join(lines) + "\n")
        print(f"{name}: {len(lines)} jobs  ->  sbatch --array=0-{len(lines) - 1} slurm/train.sbatch slurm/jobs/{name}")
