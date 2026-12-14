#!/bin/bash
#SBATCH --job-name=mine
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/mine_%j.out
# Out-of-fold false-fat mining (mashpath.hitl.mine) on a training dataset, for a
# targeted review round. $1 = run dir, $2 = dataset dir, $3 = out dir.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1
cd "$MASHPATH_ROOT"
python cluster/gpu_check.py
python -m mashpath.hitl.mine run --run "$1" --dataset "$2" \
  --exclude /scratch/$USER/hitl/reference_pool.txt --out "$3"
