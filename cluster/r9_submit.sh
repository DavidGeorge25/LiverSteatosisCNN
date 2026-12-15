#!/bin/bash
# Round r9 (docs/VESSEL_ROUND_PROTOCOL.md): build dataset_r9v on Fir from
# dataset_r8corr plus the reviewed tiles, then submit both arms, 2 seeds each.
#
#   bash cluster/r9_submit.sh /scratch/$USER/hitl/r9_changed   # dir with labels/ confidence/ hard_negatives.txt
#
# Labels and confidence are hard links into dataset_r8corr (no new inodes: scratch
# has a file-count quota); the changed tiles are then copied over them. rsync
# writes a temporary file and renames it, so the r8corr copy is never modified.
set -euo pipefail
CH="${1:?changed-tiles dir}"
O=/scratch/$USER/outputs
SRC=$O/dataset_r8corr
D=$O/dataset_r9v
[ -e "$D" ] && { echo "$D exists"; exit 1; }
mkdir -p "$D"
ln -s "$(readlink -f $SRC/images)" "$D/images"
ln -s "$(readlink -f $SRC/tissue)" "$D/tissue"
cp "$SRC/manifest.csv" "$SRC/batches.txt" "$D/"
cp -al "$SRC/labels" "$D/labels"
cp -al "$SRC/confidence" "$D/confidence"
rsync -a "$CH/labels/" "$D/labels/"
rsync -a "$CH/confidence/" "$D/confidence/"
cp "$CH/hard_negatives.txt" "$CH/known_negatives.txt" "$D/"
ln -s "$(readlink -f $O/dataset_r8corr_reserved)" "${D}_reserved"
echo "changed: $(ls $CH/labels | wc -l) labels; hard negatives: $(grep -c . $D/hard_negatives.txt)"

cd /scratch/$USER/repo_r7
export MASHPATH_ROOT=/scratch/$USER/repo_r7 MASHPATH_OUT=$O MASHPATH_DATASET=dataset_r9v
ARGS="--epochs 11 --crop 256 --batch-size 16 --base-filters 32 --weight-mode certainty --dice-target soft --legacy-batch-weight --learning-rate 0.001 --augment strong --stain-normalize none"
X=fc10511,fc10515,fc10518,fc10610,fc10512,fc10611
for s in 0 1; do
  sbatch --parsable --export=ALL --exclude=$X --time=3:00:00 --array=1-8 --job-name=r9lab_s$s \
    cluster/unet.sbatch $D/batches.txt r9lab_s$s $ARGS --seed $s
  sbatch --parsable --export=ALL --exclude=$X --time=3:00:00 --array=1-8 --job-name=r9neg_s$s \
    cluster/unet.sbatch $D/batches.txt r9neg_s$s $ARGS --seed $s \
    --empty-penalty 0.05 --empty-topk 150 --empty-penalty-ids $D/known_negatives.txt \
    --oversample-ids $D/hard_negatives.txt --oversample-factor 4
done
