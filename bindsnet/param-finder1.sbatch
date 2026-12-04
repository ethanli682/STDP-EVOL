#!/bin/bash
#SBATCH --job-name=param_finder1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00-23:50:00
#SBATCH --partition=preempt
#SBATCH --signal=B:TERM@60
#SBATCH --output=param_finder1_%j.out

# Submit from the repository root: sbatch bindsnet/param-finder1.sbatch
# Optional output: PARAM_FINDER_OUTPUT=/path/to/run sbatch bindsnet/param-finder1.sbatch
# Re-submit the same command to resume after a preemption/time limit.
set -euo pipefail
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate Para-HADES
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
SCRIPT="${PARAM_FINDER_SCRIPT:-$SLURM_SUBMIT_DIR/bindsnet/param-finder1.py}"
OUTPUT="${PARAM_FINDER_OUTPUT:-$SLURM_SUBMIT_DIR/param-finder1-runs/calibration}"
RESUME=()
if [ -f "$OUTPUT/checkpoint.json" ]; then
    RESUME=(--resume)
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
# exec lets the batch-shell SIGTERM reach Python's checkpoint handler.
exec python -u "$SCRIPT" --output "$OUTPUT" "${RESUME[@]}" "$@"
