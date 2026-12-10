#!/bin/bash
#SBATCH --job-name=census
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/censuspack_%A_%a.out
# Ten slides per array task, run one after another on one GPU: with low GPU
# priority, a job that starts should do more than one slide. The staged copies
# live in $SLURM_TMPDIR, which the scheduler clears when the job ends.
#   sbatch --array=0-25 cluster/viewer_pack.sbatch <list> <ckpt> <out> [per-task]
set -uo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
LIST="$1"; CKPT="$2"; OUT_ROOT="$3"; PER="${4:-10}"
START=$((SLURM_ARRAY_TASK_ID * PER + 1)); END=$((START + PER - 1))
cd "$MASHPATH_ROOT"
for i in $(seq $START $END); do
  SLIDE=$(sed -n "${i}p" "$LIST"); [ -n "$SLIDE" ] || continue
  STEM=$(basename "$SLIDE"); STEM="${STEM%.*}"
  [ -f "$OUT_ROOT/$STEM/meta.json" ] && { echo "done already: $STEM"; continue; }
  cp "$SLIDE" "$SLURM_TMPDIR/" || { echo "copy failed: $SLIDE"; continue; }
  python -m mashpath.viewer.precompute "$SLURM_TMPDIR/$(basename "$SLIDE")" --checkpoint "$CKPT" \
     --out "$OUT_ROOT/$STEM" --record-path "$SLIDE" --batch-size 16 --min-area 150 --no-tile-masks \
     || echo "FAILED: $SLIDE"
done
