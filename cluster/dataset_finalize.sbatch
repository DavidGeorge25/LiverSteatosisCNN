#!/bin/bash
#SBATCH --job-name=mash-ds
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000M
#SBATCH --time=0:20:00
#SBATCH --output=/scratch/%u/logs/dsfin_%j.out
#SBATCH --error=/scratch/%u/logs/dsfin_%j.out
#
# Concatenate the array's manifest fragments, derive cohort, write manifest.csv
# and batches.txt. Opens no slide, so it is cheap and safe to rerun after a
# failed task is resubmitted -- it does not re-export the slides that worked.
#
# Shares --job-name with dataset_array.sbatch so `--dependency=singleton` makes
# it wait for the whole array without anyone pasting a job id.
#
# It also exports the RESERVED batch, into its own directory, with reserved=()
# typed. Eight slides straight off Lustre is a few minutes and does not justify
# an array; and keeping it here means the training set and the held-out set are
# never produced by the same loop.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"

# ONE THREAD PER WORKER, after fir_env.sh, which sets OMP_NUM_THREADS to
# ${SLURM_CPUS_PER_TASK}. Right for a single process with threaded BLAS, wrong
# for the process pool `build_flat_dataset` uses to export the reserved batch.
# See cluster/survey_variant.sbatch for the measurement.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
TILES="${1:-150}"
DS_NAME="${2:-dataset_v2}"
# The slide list the array was driven by. Passed so `finalize_flat_dataset` can
# refuse an incomplete export: a failed array task leaves no manifest fragment,
# and without this the manifest is simply smaller and every number afterwards
# is quietly computed over a cohort short whichever animals hit a bad node.
SLIDE_LIST="${SLIDE_LIST:-/scratch/$USER/train_slides.txt}"
EXTRA=()
if [ $# -gt 2 ]; then shift 2; EXTRA=("$@"); fi
cd "$MASHPATH_ROOT"
echo "dataset:    $DS_NAME"
echo "configs:    configs/tuned.yaml ${EXTRA[*]:-}"
echo "slide list: $SLIDE_LIST ($(wc -l < "$SLIDE_LIST") slides)"
python - "$MASHPATH_OUT/$DS_NAME" "$MASHPATH_SLIDES" "$TILES" "$SLIDE_LIST" ${EXTRA[@]+"${EXTRA[@]}"} <<'PY'
import glob, sys
from pathlib import Path
from mashpath.config import MashConfig as Config
from mashpath.features.steatosis.dataset import (build_flat_dataset,
                                                 finalize_flat_dataset,
                                                 resolve_batches)
from mashpath.train.splits import RESERVED_BATCHES

out, slides_dir, tiles, slide_list = (sys.argv[1], sys.argv[2],
                                      int(sys.argv[3]), sys.argv[4])
# The SAME config stack the array used. A finalize that differed from the
# export would write a manifest describing labels that were never produced,
# and the reserved batch -- exported here, not by the array -- would be the one
# place the two teachers differed, which is the single worst place for it.
cfg = Config.from_yaml(["configs/tuned.yaml"] + sys.argv[5:])
expected = [ln.strip() for ln in open(slide_list) if ln.strip()]
df = finalize_flat_dataset(out, cfg, expect_slides=expected)
print("batches.txt:\n  " + "\n  ".join(sorted(df.batch.unique())), flush=True)

paths = sorted(set(glob.glob(f"{slides_dir}/*/*.svs")) | set(glob.glob(f"{slides_dir}/*.svs")))
batch_of, _ = resolve_batches(paths)
held = [p for p in paths if batch_of[Path(p).stem] in RESERVED_BATCHES]
if not held:
    raise SystemExit("no slides matched RESERVED_BATCHES -- the external test "
                     "would have nothing to run on; fix before training")
# Workers from the allocation rather than a hardcoded 2. Eight slides at two
# at a time is what ran this job into its wall clock on 2026-09-18, having
# exported five of them and persisted none -- `build_flat_dataset` writes at
# the end, so a timeout here loses everything it did.
import os
workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 2))
r = build_flat_dataset(held, cfg, out + "_reserved", max_tiles_per_slide=tiles,
                       seed=0, workers=min(workers, len(held)), reserved=())
print(f"reserved: {len(r)} tiles from {r.slide.nunique()} slides", flush=True)
PY
