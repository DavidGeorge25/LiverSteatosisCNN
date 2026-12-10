#!/bin/bash
#SBATCH --job-name=lqcmp
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/%u/logs/lqcmp_%A_%a.out
# One slide per task: our v4 teacher and Liver-Quant (published preset) on the
# same 120 random tissue tiles (mashpath.baselines.compare).
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
SLIDE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
STEM=$(basename "$SLIDE"); STEM="${STEM%.*}"
cp "$SLIDE" "$SLURM_TMPDIR/"
cd "$MASHPATH_ROOT"
python -m mashpath.baselines.compare --slide "$SLURM_TMPDIR/$(basename "$SLIDE")" \
  --config configs/tuned.yaml --config configs/vessel.yaml --config configs/hepatocyte_cap.yaml \
  --config configs/watershed.yaml --preset published --sample 120 --panels 0 \
  --tag "$STEM" --out /scratch/$USER/outputs/lq_compare
