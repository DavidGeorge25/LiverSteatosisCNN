#!/bin/bash
#SBATCH --job-name=unet-final
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/unetfinal_%A_%a.out
# The final model: every exported batch trains, seed = array index - 1.
#   sbatch --array=1-2 cluster/unet_final.sbatch <dataset dir> <tag> [extra args]
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
DS="$1"; TAG="$2"; shift 2
SEED=$((SLURM_ARRAY_TASK_ID - 1))
OUT="$MASHPATH_OUT/unet/$TAG/seed$SEED"
cd "$MASHPATH_ROOT"
python cluster/gpu_check.py
time python -m mashpath.train.unet --manifest "$DS/manifest.csv" --root "$DS" \
    --all-batches --out "$OUT" --reserved-root "${DS}_reserved" --seed "$SEED" "$@"
