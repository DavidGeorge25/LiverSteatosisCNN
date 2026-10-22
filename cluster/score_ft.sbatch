#!/bin/bash
#SBATCH --job-name=ftscore
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/logs/ftscore_%j.out
# Grade the fine-tuned folds (ft_r1_model) beside the legacy v4 base they
# started from and the v5 retrain, against the REFERENCE consensus, out of
# batch: cluster/score_r2.sbatch with the fine-tune's run list.
#
# Writes under outputs/hitl/student_eval_ft/ (its own copy of the consensus
# cache) so it cannot collide with score_r2.sbatch's student_tiles.csv, then
# runs finetune's own report and compare_runs, which only read CSV/JSON.
#
#   sbatch --dependency=afterany:<finetune array id> cluster/score_ft.sbatch
export MASHPATH_ROOT=/scratch/davidg25/repo_r2 MASHPATH_OUT=/scratch/davidg25/outputs
source $MASHPATH_ROOT/cluster/fir_env.sh
cd $MASHPATH_ROOT
U=/scratch/davidg25/outputs/unet
python - <<PY
import shutil
from pathlib import Path
import mashpath.hitl.student_eval as se
out = se.OUT.with_name("student_eval_ft")
out.mkdir(parents=True, exist_ok=True)
for f in ("consensus.csv", "consensus.npz"):
    shutil.copy2(se.OUT / f, out / f)
se.OUT = out
names = ["legacy_v4=r1_v4_legacy", "legacy_v5=r1_v5_legacy", "ft_v4=ft_r1_model"]
runs = {k: Path("$U")/v for k, v in (n.split("=") for n in names) if (Path("$U")/v).exists()}
print("runs:", {k: str(v) for k, v in runs.items()})
df = se.score(runs, root=Path("/scratch/davidg25/outputs/dataset_r1v4"))
print(df.to_string(index=False))
print("tiles ->", out / "student_tiles.csv")
PY
echo
echo "=== finetune report ==="
python -m mashpath.train.finetune report $U/ft_r1_model
echo
echo "=== compare_runs base=r1_v4_legacy ft=ft_r1_model ==="
# compare_runs writes outputs/unet/compare/ under the cwd; keep that out of the repo.
mkdir -p /scratch/$USER/hitl/ft_compare && cd /scratch/$USER/hitl/ft_compare
python -m mashpath.train.compare_runs base=$U/r1_v4_legacy ft=$U/ft_r1_model
echo "compare tables -> /scratch/$USER/hitl/ft_compare/outputs/unet/compare/"
