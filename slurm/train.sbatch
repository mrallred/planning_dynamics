#!/bin/bash
# Train one network per array task on kempner_cpu.
#
#   sbatch --array=0-9 slurm/train.sbatch slurm/jobs/core.txt
#   sbatch --array=0 -c 4 --mem=16G slurm/train.sbatch slurm/jobs/pilot.txt --outdir $PLANDYN_DATA/pilot_c4
#
# Task i trains the network on line i+1 of the job table. Extra arguments after the table are
# appended to every line. Submit from the repo root (log paths are relative to it).
#SBATCH --job-name=plandyn
#SBATCH --account=kempner_schung_lab
#SBATCH --partition=kempner_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2              # set from the pilot (2, 4 or 8)
#SBATCH --mem=8G                       # must stay <= 4G x cpus-per-task on kempner_cpu
#SBATCH --time=3-00:00:00              # required; max 7 days
#SBATCH --output=logs/%x_%A_%a.out     # %x job name, %A array ID, %a task index
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --open-mode=append             # keep old log lines when a task is rerun
##SBATCH --mail-type=END,FAIL          # remove one '#' from these two lines for email
##SBATCH --mail-user=<EMAIL>

set -euo pipefail
JOBFILE=${1:?usage: sbatch --array=0-N slurm/train.sbatch slurm/jobs/<table>.txt [extra args]}
shift
EXTRA="$*"

module load python
# If 'mamba activate' fails in batch jobs, uncomment the next line (see SLURM_GUIDE section 2.6)
# eval "$(mamba shell hook --shell bash)"
mamba activate plandyn
cd "$SLURM_SUBMIT_DIR"

ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBFILE")
if [ -z "$ARGS" ]; then echo "no line $((SLURM_ARRAY_TASK_ID + 1)) in $JOBFILE"; exit 1; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID cores=$SLURM_CPUS_PER_TASK args: $ARGS $EXTRA"
echo "PLANDYN_DATA=${PLANDYN_DATA:-<unset: using repo/results>}"

python -m plandyn.train $ARGS $EXTRA --device cpu --resume 1
