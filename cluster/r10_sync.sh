#!/bin/bash
# Run locally: send round r9/r10 code and review records to Fir (no images), then submit.
set -euo pipefail
cd "$(dirname "$0")/.."
H=/scratch/davidg25/hitl; R=/scratch/davidg25/repo_r7
rsync -a mashpath/train/unet.py fir:$R/mashpath/train/
rsync -a mashpath/hitl/{mine,vessel_round,build_r10,ranker}.py fir:$R/mashpath/hitl/
rsync -a cluster/{build_r10.sbatch,floorcal_r9.sbatch,r10_submit.sh,unet.sbatch} fir:$R/cluster/
for r in r9_vessel_model r10_vessel_model; do
  rsync -a --include='picked_objects.csv' --include='scored_suspects.csv' --include='verdicts/***' \
    --include='kit/' --include='kit/*.json' --exclude='*' outputs/hitl/rounds/$r/ fir:$H/$r/
done
rsync -a outputs/hitl/nonliver/flagged.txt fir:$H/nonliver_flagged.txt
ssh fir "ls $H/r10_vessel_model/kit | wc -l; ls $H/r9_vessel_model/kit | wc -l"
ssh fir "bash $R/cluster/r10_submit.sh"
