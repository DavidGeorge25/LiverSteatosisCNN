#!/bin/bash
#SBATCH --job-name=mash-ds-guard
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
#SBATCH --time=0:10:00
#SBATCH --output=/scratch/%u/logs/dsguard_%j.out
#SBATCH --error=/scratch/%u/logs/dsguard_%j.out
#
# Resubmit the array tasks that failed, and stand guard again until none do.
#
#   sbatch --dependency=afterany:<array-job-id> cluster/dataset_guard.sbatch \
#          <array-job-id> <slide-list> <tiles> <ds-name> [round] [configs...]
#
# WHY THIS EXISTS. `finalize_flat_dataset` refuses an incomplete export, which
# is the right behaviour -- a dataset silently short four animals is worse than
# a job that stops. But "stops" is unhelpful at 3 a.m.: one array task dying on
# a transient Lustre stat fault then blocks the finalize, and the training that
# was queued behind it never runs at all.
#
# The failures this recovers from are transient by construction. A slide that
# is genuinely unreadable -- the truncated R26-122-14_HE, say -- fails every
# round, and after MAX_ROUNDS this stops trying and says so rather than
# resubmitting for ever.
#
# NOT a substitute for looking at the logs. It records every resubmission so
# the morning's question ("did this export cleanly?") has an answer that is not
# "probably".
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"

ARRAY_ID="${1:?usage: sbatch ... cluster/dataset_guard.sbatch <array-id> <list> <tiles> <ds> [round] [cfg...]}"
LIST="${2:?slide list}"
TILES="${3:-150}"
DS_NAME="${4:-dataset_v2}"
ROUND="${5:-1}"
MAX_ROUNDS=4
if [ $# -gt 5 ]; then shift 5; EXTRA=("$@"); else EXTRA=(); fi

cd "$MASHPATH_ROOT"

# Task indices that did not reach COMPLETED. `sacct` reports the array as
# "<job>_<index>" for finished tasks and "<job>_[a-b]" for pending ranges; only
# the first form is of interest here.
FAILED=$(sacct -j "$ARRAY_ID" --format=JobID,State -n 2>/dev/null \
    | grep -v '\.' \
    | awk '$2 != "COMPLETED" && $2 != "RUNNING" && $2 != "PENDING" {print $1}' \
    | grep -oE "_[0-9]+$" | tr -d '_' | sort -n -u | tr '\n' ',' | sed 's/,$//')

echo "round $ROUND of $MAX_ROUNDS   array $ARRAY_ID   dataset $DS_NAME"
if [ -z "$FAILED" ]; then
    echo "no failed tasks; the export is complete as far as slurm is concerned"
    exit 0
fi
echo "failed task indices: $FAILED"

if [ "$ROUND" -ge "$MAX_ROUNDS" ]; then
    echo "MAX_ROUNDS reached and these tasks still fail. They are not transient."
    echo "Look at /scratch/$USER/logs/ds_${ARRAY_ID}_<index>.out before rerunning"
    echo "finalize -- it will refuse the export while they are missing, which is"
    echo "the point."
    exit 1
fi

NEW=$(sbatch --parsable --array="$FAILED" cluster/dataset_array.sbatch \
        "$LIST" "$TILES" "$DS_NAME" ${EXTRA[@]+"${EXTRA[@]}"})
echo "resubmitted as $NEW"

NEXT=$((ROUND + 1))
GUARD=$(sbatch --parsable --dependency="afterany:$NEW" cluster/dataset_guard.sbatch \
        "$NEW" "$LIST" "$TILES" "$DS_NAME" "$NEXT" ${EXTRA[@]+"${EXTRA[@]}"})
echo "next guard is $GUARD"

# Rebuild the chain that the original finalize was the head of. Whatever
# finalize was queued before this guard ran has already seen an incomplete
# export and refused, and a job that has exited cannot be un-exited -- so
# anything queued `afterok` on it will never start. Without this, recovering
# the missing slides would fix the dataset and still leave the training
# unstarted, which is the failure this guard exists to prevent.
#
# Queued `afterok` on the resubmitted array, not on the guard: if those tasks
# fail again the next guard round handles it, and finalize must not run on a
# still-incomplete export.
FIN=$(sbatch --parsable --dependency="afterok:$NEW" cluster/dataset_finalize.sbatch \
        "$TILES" "$DS_NAME" ${EXTRA[@]+"${EXTRA[@]}"})
echo "re-queued finalize as $FIN"

if [ -n "${GUARD_TRAIN_TAG:-}" ]; then
    TRAIN=$(MASHPATH_DATASET="$DS_NAME" sbatch --parsable \
            --dependency="afterok:$FIN" --array=1-8 cluster/unet.sbatch \
            "$MASHPATH_OUT/$DS_NAME/batches.txt" "$GUARD_TRAIN_TAG" \
            ${GUARD_TRAIN_ARGS:-})
    echo "re-queued training as $TRAIN (tag $GUARD_TRAIN_TAG)"
fi
