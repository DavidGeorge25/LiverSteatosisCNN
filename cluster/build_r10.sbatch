#!/bin/bash
#SBATCH --job-name=build_r10
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/build_r10_%j.out
# Build a relabelled dataset with not-fat masks (mashpath.hitl.build_r10).
# Arguments after the sbatch script are passed straight through.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1
cd "$MASHPATH_ROOT"
python cluster/gpu_check.py
python -m mashpath.hitl.build_r10 "$@"
