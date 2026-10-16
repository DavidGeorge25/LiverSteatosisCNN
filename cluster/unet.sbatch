#!/bin/bash
#SBATCH --job-name=mash-unet
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000M
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/%u/logs/unet_%A_%a.out
#SBATCH --error=/scratch/%u/logs/unet_%A_%a.out
#
# Leave-one-batch-out, one fold per array task. The list of held-out batches is
# a file, one batch name per line, so a fold that dies can be resubmitted on its
# own without renumbering the others:
#
#   DS=$MASHPATH_OUT/dataset_v2
#   sbatch --array=1-$(wc -l < $DS/batches.txt) cluster/unet.sbatch $DS/batches.txt
#
# A second argument names the run, and the results land in
# $MASHPATH_OUT/unet/<tag>/<batch> instead of $MASHPATH_OUT/unet/lobo/<batch>.
# Anything that changes what the model learns gets its own tag, because the
# only way to say a change helped is to have the run it replaced still on
# disk. Any further arguments are passed through to `mashpath.train.unet`:
#
#   sbatch --array=1-8 cluster/unet.sbatch $DS/batches.txt \
#       lobo_certainty --weight-mode certainty
#
# batches.txt is written by dataset_finalize.sbatch from the manifest itself,
# so the fold list cannot disagree with the data -- deriving it by hand is one
# mistyped batch name away from a fold that trains on everything and validates
# on nothing, which `split_by_batch` would catch, and one away from a fold that
# silently omits a batch, which nothing would.
#
# 8 cpus, not more: the input pipeline decodes three PNGs per tile and runs the
# colour augmentation through tf.numpy_function, so it is CPU-bound before it is
# GPU-bound -- but past ~8 workers the GIL in that numpy_function stops it
# scaling and the extra cores are billed for nothing.
#
# 6 h covers 15 epochs over ~33,000 tiles at 256 px with early stopping at
# patience 4; most folds should stop well before that. If a fold hits the wall
# clock, the checkpoint at best.keras is still there -- but the summary.json is
# not, so treat a missing summary as a failed fold rather than a slow one.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"
LIST="${1:?usage: sbatch --array=1-N cluster/unet.sbatch <batch-list-file> [tag] [extra args...]}"
shift
# Not `[ $# -gt 0 ] && shift`: under `set -e` that line is the last command in
# its own right, so a zero-argument invocation would exit 1 here and the fold
# would look like it failed before it started.
TAG="${1:-lobo}"
if [ $# -gt 0 ]; then shift; fi
HELD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
[ -n "$HELD" ] || { echo "no batch at index $SLURM_ARRAY_TASK_ID"; exit 1; }

# Which exported dataset to train on. Set MASHPATH_DATASET when the teacher
# has changed and its labels went to their own directory -- a fold trained on
# dataset_v3 and reported next to one trained on dataset_v2 is comparing two
# things at once, so the dataset name belongs in the run tag as well.
DS="$MASHPATH_OUT/${MASHPATH_DATASET:-dataset_v2}"
OUT="$MASHPATH_OUT/unet/$TAG/$HELD"
echo "held-out batch: $HELD"
echo "run tag:        $TAG"
echo "extra args:     $*"
# Echoed because it is the one thing that can silently invalidate a comparison:
# MASHPATH_DATASET not propagating leaves this training on dataset_v2 while the
# run tag says v3, and nothing in the output would ever mention it.
echo "dataset:        $DS"
echo "reserved:       ${DS}_reserved"
[ -f "$DS/manifest.csv" ] || { echo "no manifest at $DS"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$MASHPATH_ROOT"
# Fail loudly if the GPU is not actually visible to TensorFlow. Three different
# faults -- no GPU allocated, a GPU TF cannot see, a GPU it silently falls off
# -- all look identical from the training loop, and all look like "it is slow".
python cluster/gpu_check.py

time python -m mashpath.train.unet \
    --manifest "$DS/manifest.csv" --root "$DS" \
    --held-out "$HELD" --out "$OUT" \
    --reserved-root "${DS}_reserved" "$@"
