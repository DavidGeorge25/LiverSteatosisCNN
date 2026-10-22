#!/bin/bash
#SBATCH --job-name=r4score
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/r4score_%j.out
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
names = ["legacy_v4=r1_v4_legacy", "legacy_v5=r1_v5_legacy", "packed_v4=r1_v4", "packed_v5=r1_v5",
         "soft_v4=r2_v4_soft", "soft_v5=r2_v5_soft", "soft_lr3e4_v4=r2_v4_soft_lr3e4", "soft_lr3e4_v5=r2_v5_soft_lr3e4",
         "hard_v4=r3_v4_hard", "hard_v5=r3_v5_hard", "ft_v4=ft_r1_model",
         "legacy_v6=r4_v6_legacy", "soft_v6=r4_v6_soft", "hard_v6=r4_v6_hard"]
runs = {k: Path("$U")/v for k, v in (n.split("=") for n in names) if (Path("$U")/v).exists()}
df = se.score(runs, root=Path("/scratch/davidg25/outputs/dataset_r1v4"))
print(df.to_string(index=False))
PY
