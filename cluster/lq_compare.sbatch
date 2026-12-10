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
# One BLAS thread, after fir_env.sh (which sets OMP_NUM_THREADS to the
# allocation). Threaded BLAS spun forever inside skimage's moments (eccentricity)
# on six large CCl4 slides on 2026-12-09; single-threaded, the same tile takes 0.1 s.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1
SLIDE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
STEM=$(basename "$SLIDE"); STEM="${STEM%.*}"
cp "$SLIDE" "$SLURM_TMPDIR/"
cd "$MASHPATH_ROOT"
python -m mashpath.baselines.compare --slide "$SLURM_TMPDIR/$(basename "$SLIDE")" \
  --config configs/tuned.yaml --config configs/vessel.yaml --config configs/hepatocyte_cap.yaml \
  --config configs/watershed.yaml --preset published --sample 120 --panels 0 \
  --tag "$STEM" --out /scratch/$USER/outputs/lq_compare
