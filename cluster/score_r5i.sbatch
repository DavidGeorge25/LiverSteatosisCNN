#!/bin/bash
#SBATCH --job-name=r5iscore
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/r5iscore_%j.out
# Grade every fold set so far -- r1 legacy/packed, r2 soft, r3 hard, the
# fine-tune, and round 4 (dataset v6: corrector refit on r1+r2 reviews, the
# 1,094 non-liver tiles dropped) -- against the REFERENCE consensus, out of
# batch: cluster/score_r3.sbatch plus the three r4_v6 run tags (legacy batch
# weight, the default soft Dice target, the hard Dice target).
export MASHPATH_ROOT=/scratch/davidg25/repo_r2 MASHPATH_OUT=/scratch/davidg25/outputs
source $MASHPATH_ROOT/cluster/fir_env.sh
cd $MASHPATH_ROOT
U=/scratch/davidg25/outputs/unet
python - <<PY
import mashpath.hitl.student_eval as se
from pathlib import Path
names = ["legacy_v4=r1_v4_legacy", "legacy_v5=r1_v5_legacy", "legacy_v6=r4_v6_legacy", "legacy_v5_nolung=r5_v5nolung_legacy", "legacy_v6_s1=r5_v6_legacy_s1", "legacy_v4_s1=r3s1_v4_legacy", "legacy_v5_s1=r3s1_v5_legacy"]
runs = {k: Path("$U")/v for k, v in (n.split("=") for n in names) if (Path("$U")/v).exists()}
df = se.score(runs, root=Path("/scratch/davidg25/outputs/dataset_r1v4"))
print(df.to_string(index=False))
PY
