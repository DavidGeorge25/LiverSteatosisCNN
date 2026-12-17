#!/bin/bash
# One retrain arm end to end on Fir: build (build_r10 options after --), train
# 2 seeds (SEEDS="0 1" by default) x 8 folds, grade both seeds on every set (incl. the work fields).
#   bash cluster/arm_submit.sh NAME "TRAIN EXTRA ARGS" -- BUILD ARGS...
# reuse:DATASET[:BUILDJOB] instead of build args trains on an existing (or still building) dataset
set -euo pipefail
arm=$1; extra=$2; shift 3
O=/scratch/$USER/outputs; H=/scratch/$USER/hitl; R=/scratch/$USER/repo_r7
cd $R
export MASHPATH_ROOT=$R MASHPATH_OUT=$O
X=fc10511,fc10515,fc10518,fc10610,fc10512,fc10611
GRES=${GRES:---gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1}   # 3 h limits or less: longer jobs miss the b1 partition and queue ~10 h
if [[ "${1:-}" == reuse:* ]]; then
  spec=${1#reuse:}; ds=${spec%%:*}; D=$O/$ds; dep=""
  [[ "$spec" == *:* ]] && dep="--dependency=afterok:${spec#*:}"
else
  ds=dataset_$arm; D=$O/$ds
  B=$(sbatch --parsable --export=ALL --exclude=$X $GRES --time=2:55:00 cluster/build_r10.sbatch \
    --run $O/unet/r8_corr_s0 --dataset $O/dataset_r8corr --round $H/r9_vessel_model --round $H/r10_vessel_model \
    --exclude $H/reference_pool.txt --nonliver $H/nonliver_flagged.txt --out $D "$@")
  dep="--dependency=afterok:$B"; echo "build $arm: $B"
fi
ARGS="--epochs 11 --crop 256 --batch-size 16 --base-filters 32 --weight-mode certainty --dice-target soft --legacy-batch-weight --learning-rate 0.001 --augment strong --stain-normalize none"
extra=${extra//@D/$D}
TRAIN=(); SEEDS=${SEEDS:-0 1}; : > /tmp/sel_$$.txt
for s in $SEEDS; do
  j=$(sbatch --parsable $dep --export=ALL,MASHPATH_DATASET=$ds --exclude=$X \
    $GRES --time=${TRAIN_TIME:-1:20:00} --array=1-8 --job-name=${arm}_s$s cluster/unet.sbatch $D/batches.txt ${arm}_s$s $ARGS --seed $s $extra)
  TRAIN+=($j); echo "train ${arm}_s$s: $j"
  echo "${arm}_s$s=$O/unet/${arm}_s$s" >> /tmp/sel_$$.txt
done
mv /tmp/sel_$$.txt $H/sel_runs_$arm.txt
G=$(sbatch --parsable --export=ALL --exclude=$X $GRES --time=1:10:00 --dependency=afterany:$(IFS=:; echo "${TRAIN[*]}") \
  --array=1-$(wc -l < $H/sel_runs_$arm.txt) cluster/floorcal_sel.sbatch $H/sel_runs_$arm.txt $H/floorcal_sel)
echo "grade $arm: $G"
