#!/bin/bash
#SBATCH --job-name=floorcal_sel
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/%u/logs/floorcal_sel_%A_%a.out
# One run per array task (line N of $1: NAME=DIR or NAME=DIR1+DIR2 for a seed
# ensemble), graded on CCl4, R22-354, the held-back reference and the
# pathologist's work fields. $2 = output dir; anything after is passed on
# (e.g. --tta 4).
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
SPEC=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
OUTDIR=$2; shift 2
cd "$MASHPATH_ROOT"
python cluster/gpu_check.py
O=/scratch/$USER/outputs
python -m mashpath.hitl.floorcal run --run "$SPEC" \
  --reference /scratch/$USER/hitl/reference/r2_path --work /scratch/$USER/hitl/reference/work_path \
  --out "$OUTDIR" --src $O/dataset_r1v4 --reserved $O/dataset_r1v4_reserved \
  --exclude /scratch/$USER/hitl/reference_pool.txt "$@"
