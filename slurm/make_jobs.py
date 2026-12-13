"""Writes the job tables in slurm/jobs/ (one network per line).  python slurm/make_jobs.py

  core.txt            planning_only and continual, seeds 31-35
  control_jitter.txt  continual_jitter (9-11 iterations per step), seeds 31-35
The same seed gives the same maze in every condition.
"""
from pathlib import Path

SEEDS = [31, 32, 33, 34, 35]
JOBS = Path(__file__).resolve().parent / "jobs"

tables = {
    "core.txt": [f"--condition {c} --seed {s}" for c in ["planning_only", "continual"] for s in SEEDS],
    "control_jitter.txt": [f"--condition continual_jitter --seed {s}" for s in SEEDS],
}

if __name__ == "__main__":
    JOBS.mkdir(exist_ok=True)
    for name, lines in tables.items():
        (JOBS / name).write_text("\n".join(lines) + "\n")
        print(f"{name}: {len(lines)} jobs  ->  sbatch --array=0-{len(lines) - 1} slurm/train.sbatch slurm/jobs/{name}")
