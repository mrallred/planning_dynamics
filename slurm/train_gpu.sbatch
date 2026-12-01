#!/bin/bash
# GPU fallback (SLURM_GUIDE Appendix A): K networks share one GPU.
#   sbatch --array=0-1 slurm/train_gpu.sbatch slurm/jobs/core.txt 5
# Task i trains lines i*K ... i*K+K-1 of the job table. Untested on GPU so far: pilot first.
#SBATCH --job-name=plandyn-gpu
#SBATCH --account=kempner_schung_lab
#SBATCH --partition=kempner            # A100; or -p kempner_requeue (preemptible; training resumes)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16             # per-GPU maximum, shared by the K networks
#SBATCH --mem=64G
#SBATCH --time=2-00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --open-mode=append

set -euo pipefail
JOBFILE=${1:?usage: sbatch --array=0-N slurm/train_gpu.sbatch slurm/jobs/<table>.txt [K]}
K=${2:-5}

module load python
eval "$(conda shell.bash hook)"        # makes 'conda activate' work in non-interactive batch shells
conda activate plandyn
cd "$SLURM_SUBMIT_DIR"

mapfile -t LINES < "$JOBFILE"
START=$(( SLURM_ARRAY_TASK_ID * K ))
THREADS=$(( SLURM_CPUS_PER_TASK / K ))
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID lines=$START..$((START+K-1)) threads/net=$THREADS"
nvidia-smi --query-gpu=name,memory.total --format=csv

pids=()
for (( i=START; i<START+K && i<${#LINES[@]}; i++ )); do
    echo "launching line $i: ${LINES[$i]}"
    python -m plandyn.train ${LINES[$i]} --device cuda --resume 1 \
        > "logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_line${i}.log" 2>&1 &
    pids+=($!)
done

status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit $status
