#!/bin/bash
# Round r10 (docs/VESSEL_ROUND_PROTOCOL.md): build both datasets on Fir, train both
# arms (2 seeds x 8 folds) once each build finishes, grade all four runs afterwards.
#   bash cluster/r10_submit.sh
set -euo pipefail
O=/scratch/$USER/outputs; H=/scratch/$USER/hitl; R=/scratch/$USER/repo_r7
cd $R
export MASHPATH_ROOT=$R MASHPATH_OUT=$O
X=fc10511,fc10515,fc10518,fc10610,fc10512,fc10611
COMMON="--run $O/unet/r8_corr_s0 --dataset $O/dataset_r8corr --round $H/r9_vessel_model --round $H/r10_vessel_model --exclude $H/reference_pool.txt --nonliver $H/nonliver_flagged.txt"
B_rev=$(sbatch --parsable --export=ALL --exclude=$X cluster/build_r10.sbatch $COMMON --out $O/dataset_r10rev)
B_auto=$(sbatch --parsable --export=ALL --exclude=$X cluster/build_r10.sbatch $COMMON --out $O/dataset_r10auto \
  --auto $H/r10_vessel_model/scored_suspects.csv --add-below 0.01 --neg-above 0.97)
echo "build: rev $B_rev auto $B_auto"
ARGS="--epochs 11 --crop 256 --batch-size 16 --base-filters 32 --weight-mode certainty --dice-target soft --legacy-batch-weight --learning-rate 0.001 --augment strong --stain-normalize none"
TRAIN=()
for arm in r10rev r10auto; do
  dep=$B_rev; [ $arm = r10auto ] && dep=$B_auto
  D=$O/dataset_$arm
  for s in 0 1; do
    j=$(sbatch --parsable --dependency=afterok:$dep --export=ALL,MASHPATH_DATASET=dataset_$arm --exclude=$X \
      --time=3:00:00 --array=1-8 --job-name=${arm}_s$s cluster/unet.sbatch $D/batches.txt ${arm}_s$s $ARGS --seed $s \
      --neg-dir negatives --neg-weight 0.05 --empty-penalty 0.05 --empty-topk 150 \
      --empty-penalty-ids $D/known_negatives.txt --oversample-ids $D/oversample.txt --oversample-factor 4)
    TRAIN+=($j); echo "train ${arm}_s$s: $j"
  done
done
U=$O/unet
printf "r10rev=$U/r10rev_s0\nr10rev_s1=$U/r10rev_s1\nr10auto=$U/r10auto_s0\nr10auto_s1=$U/r10auto_s1\n" > $H/floorcal_r10_runs.txt
sed 's|floorcal_r9|floorcal_r10|g' cluster/floorcal_r9.sbatch > cluster/floorcal_r10.sbatch
G=$(sbatch --parsable --export=ALL --exclude=$X --dependency=afterany:$(IFS=:; echo "${TRAIN[*]}") \
  --array=1-4 cluster/floorcal_r10.sbatch $H/floorcal_r10_runs.txt)
echo "grade: $G"
