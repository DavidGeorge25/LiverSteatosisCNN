#!/bin/bash
#SBATCH --job-name=floorcal_r9
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/%u/logs/floorcal_%A_%a.out
# One run per array task: floor calibration (mashpath.hitl.floorcal) against the
# CCl4 cohort, R22-354 and the pathologist reference, under the same output rule.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
SPEC=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
cd "$MASHPATH_ROOT"
python cluster/gpu_check.py
O=/scratch/$USER/outputs
python -m mashpath.hitl.floorcal run --run "$SPEC" \
  --reference /scratch/$USER/hitl/reference/r2_path --out /scratch/$USER/hitl/floorcal_r9 \
  --src $O/dataset_r1v4 --reserved $O/dataset_r1v4_reserved --exclude /scratch/$USER/hitl/reference_pool.txt
