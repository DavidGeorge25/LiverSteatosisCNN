#!/bin/bash
# Round r11 (docs/VESSEL_ROUND_PROTOCOL.md): r10rev with not-fat masks restricted to
# vessel / nonliver / artifact verdicts (clearing and fat_micro left as labelled).
# Build on Fir, train 2 seeds x 8 folds, grade.
#   bash cluster/r11_submit.sh
set -euo pipefail
O=/scratch/$USER/outputs; H=/scratch/$USER/hitl; R=/scratch/$USER/repo_r7
cd $R
export MASHPATH_ROOT=$R MASHPATH_OUT=$O
X=fc10511,fc10515,fc10518,fc10610,fc10512,fc10611
arm=r11ves; D=$O/dataset_$arm
B=$(sbatch --parsable --export=ALL --exclude=$X cluster/build_r10.sbatch \
  --run $O/unet/r8_corr_s0 --dataset $O/dataset_r8corr --round $H/r9_vessel_model --round $H/r10_vessel_model \
  --exclude $H/reference_pool.txt --nonliver $H/nonliver_flagged.txt --out $D --neg-classes vessel,nonliver,artifact)
echo "build: $B"
ARGS="--epochs 11 --crop 256 --batch-size 16 --base-filters 32 --weight-mode certainty --dice-target soft --legacy-batch-weight --learning-rate 0.001 --augment strong --stain-normalize none"
TRAIN=()
for s in 0 1; do
  j=$(sbatch --parsable --dependency=afterok:$B --export=ALL,MASHPATH_DATASET=dataset_$arm --exclude=$X \
    --time=3:00:00 --array=1-8 --job-name=${arm}_s$s cluster/unet.sbatch $D/batches.txt ${arm}_s$s $ARGS --seed $s \
    --neg-dir negatives --neg-weight 0.05 --empty-penalty 0.05 --empty-topk 150 \
    --empty-penalty-ids $D/known_negatives.txt --oversample-ids $D/oversample.txt --oversample-factor 4)
  TRAIN+=($j); echo "train ${arm}_s$s: $j"
done
U=$O/unet
printf "r11ves=$U/r11ves_s0\nr11ves_s1=$U/r11ves_s1\n" > $H/floorcal_r11_runs.txt
sed 's|floorcal_r9|floorcal_r11|g' cluster/floorcal_r9.sbatch > cluster/floorcal_r11.sbatch
G=$(sbatch --parsable --export=ALL --exclude=$X --dependency=afterany:$(IFS=:; echo "${TRAIN[*]}") \
  --array=1-2 cluster/floorcal_r11.sbatch $H/floorcal_r11_runs.txt)
echo "grade: $G"
