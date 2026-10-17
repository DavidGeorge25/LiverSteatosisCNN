#!/bin/bash
#SBATCH --job-name=mash-finetune
#SBATCH --account=def-wangd123
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/finetune_%A_%a.out
#SBATCH --error=/scratch/%u/logs/finetune_%A_%a.out
#
# Fine-tune each leave-one-batch-out fold on a round of expert corrections,
# one fold per array task -- the same fold list unet.sbatch trained from, so
# fold N here is the checkpoint fold N there produced:
#
#   BASE=$MASHPATH_OUT/unet/lobo_v4_certainty           # trained folds
#   REFINED=/scratch/$USER/hitl/refined/r1_path         # apply.refine_dataset
#   REF=/scratch/$USER/hitl/reference/r1_path           # ingest.py consensus
#   DS=$MASHPATH_OUT/dataset_v4                         # supplies unreviewed tiles
#   sbatch --array=1-8 cluster/finetune.sbatch $DS/batches.txt $BASE $REFINED $REF \
#       ft_r1_path [extra args for mashpath.train.finetune...]
#
# Results land in $MASHPATH_OUT/unet/<tag>/<batch>, beside the run they were
# fine-tuned from, then:
#   python -m mashpath.train.finetune report $MASHPATH_OUT/unet/<tag>
#   python -m mashpath.train.compare_runs base=$BASE ft=$MASHPATH_OUT/unet/<tag>
#
# REFINED is usually built on the laptop (where the candidate enumeration and
# the review packages live) and copied WITHOUT symlinks:
#   rsync -r --info=stats1 outputs/hitl/refined/r1_path/ fir:/scratch/$USER/hitl/refined/r1_path/
# `-r` without `-l` skips the per-tile links back into the laptop's dataset,
# so only the reviewed tiles' labels/weights travel; MASHPATH_DATASET (or the
# DS passed as --source-root below) supplies every other file.
#
# Wall clock: a fold's fine-tune is minutes (early stopping on a few hundred
# tiles); the evaluation predicts the held-out batch and the reserved batch
# TWICE (base and fine-tuned), ~10k tiles, which is most of the 3 h budget on
# a slow node and ~15 min on an H100.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"
usage="usage: sbatch --array=1-N cluster/finetune.sbatch <batch-list> <base-run> <refined> <reference> [tag] [extra...]"
LIST="${1:?$usage}"; BASE="${2:?$usage}"; REFINED="${3:?$usage}"; REF="${4:?$usage}"
shift 4
TAG="${1:-ft}"
if [ $# -gt 0 ]; then shift; fi
HELD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
[ -n "$HELD" ] || { echo "no batch at index $SLURM_ARRAY_TASK_ID"; exit 1; }

DS="$MASHPATH_OUT/${MASHPATH_DATASET:-dataset_v4}"
OUT="$MASHPATH_OUT/unet/$TAG/$HELD"
echo "held-out batch: $HELD"
echo "base run:       $BASE/$HELD/best.keras"
echo "refined:        $REFINED"
echo "reference:      $REF"
echo "source dataset: $DS"
echo "reserved:       ${DS}_reserved"
echo "out:            $OUT"
echo "extra args:     $*"
[ -f "$BASE/$HELD/best.keras" ] || { echo "no checkpoint $BASE/$HELD/best.keras"; exit 1; }
[ -f "$REFINED/manifest.csv" ] || { echo "no refined manifest at $REFINED"; exit 1; }
[ -f "$DS/manifest.csv" ] || { echo "no source manifest at $DS"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$MASHPATH_ROOT"
python cluster/gpu_check.py

time python -m mashpath.train.finetune \
    --run "$BASE" --fold "$HELD" \
    --refined "$REFINED" --source-root "$DS" --teacher-root "$DS" \
    --reference "$REF" --reserved-root "${DS}_reserved" \
    --out "$OUT" "$@"
