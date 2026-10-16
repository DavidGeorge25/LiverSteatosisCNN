#!/bin/bash
#SBATCH --job-name=mash-ds
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000M
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/%u/logs/ds_%A_%a.out
#SBATCH --error=/scratch/%u/logs/ds_%A_%a.out
#
# 1:30, not 0:30. Most slides finish in 13-55 s. A minority take 25+ MINUTES
# for the same 150 tiles, and the cost is real CPU, not I/O or a hang: a stuck
# task sampled on 2026-09-18 was burning 499 CPU ticks per 5 s -- one full core,
# flat out -- 27 minutes in, with read_bytes at 0. It is NOT the thread
# interaction that `mashpath/core/__init__.py` documents (that one is a stall,
# this one is arithmetic), and it is not slide size: R25-079_22 and _27 are the
# same 1 GB Jaya slides and finish in 15 and 23 s.
#
# IT IS THE NODE, NOT THE WORK. Profiled on R25-079_12 on a quiet node, the
# whole slide costs about 40 SECONDS: detect_tissue 0.6 s, iter_tiles 0.1 s,
# consensus 0.26 s/tile through the full nine-member ensemble at ~97 components
# a tile. Nothing in this workload takes twenty-five minutes.
#
# Fir's compute nodes are shared and heavily so. Sampled 2026-09-17 while this
# array was running: fc30554 at 178 of 192 CPUs and 766 of 768 GB allocated
# across NINE users, fc30555 the same. This workload is memory-bound numpy and
# skimage, so on a node in that state it crawls -- at 100% of its own core, so
# `ps` and `sacct` both report a process working hard rather than waiting.
#
# Two profiling attempts were themselves eaten by the same contention (one hit
# its own 30-minute limit still inside the extract loop, for work that takes 9
# seconds when the node is free), which is the cleanest demonstration available
# that wall-clock per task here measures the cluster and not this repository.
#
# So 1:30 buys headroom against a shared node, NOT against a large computation.
# Do not tune the algorithm on these numbers; profile on a quiet node first.
#
# There IS a real optimisation available, just not the explanation for the
# above: `regionprops` computes an inertia tensor for `eccentricity` and a
# convex hull for `solidity` on EVERY component, while `classify` checks area
# first and never reads either property outside
# [micro_min_area_um2, max_area_um2]. Computing them lazily would cut the work
# meaningfully. It changes the hot path that produces the exported labels, so
# it wants `tests/hard_tiles.py` and `tests/regression_steatosis.py` to prove
# byte-identity, and it should not be done while an export is in flight.
#
# At 0:30 three tasks hit the wall, and a TIMEOUT is worse than a crash here:
# the task is billed its full wall clock, leaves no manifest fragment, and
# `finalize_flat_dataset` then refuses the whole export. The resubmission
# dataset_guard.sbatch does would have inherited the same limit and timed out
# again, four rounds deep.
#
# Export one slide's pseudo-label tiles. One slide per array task, because a
# slide read straight off Lustre costs ~82x what the same read costs on local
# disk -- measured on this cluster, see ballooning_range.sbatch. The whole
# collection in one job would spend its wall clock on per-operation latency,
# not on segmentation. Staged to node-local NVMe it is ~30 s a slide.
#
# CAP THE ARRAY. Submitting every task at once made 219 jobs `cp` a ~500 MB
# slide off Lustre in the same instant last time; they all timed out having
# barely started and billed the group ~9,750 core-hours, because a TIMEOUT
# charges the full wall clock. %15 is the cap that worked.
#
#   cd $MASHPATH_ROOT
#   awk -F/ '!seen[$NF]++' cluster/.dripped \
#     | grep -v '2025-03-28_Celina' > /scratch/$USER/train_slides.txt
#
# `awk -F/ '!seen[$NF]++'` dedupes on the FILENAME, which is what matters:
# R26-122-1_HE_70.svs is listed both at the top of slides/ and inside its batch
# folder, and exporting it twice would write the same tile ids twice and weight
# that animal double. (`sort -u -t/ -k6` looks like it would do this and does
# not -- the top-level path has one fewer field, so the two lines never
# compare equal. It returns 261.) Expect 252 lines: 260 slides minus the 8
# reserved.
#   sbatch --array=1-$(wc -l < /scratch/$USER/train_slides.txt)%15 \
#          cluster/dataset_array.sbatch /scratch/$USER/train_slides.txt
#   sbatch --dependency=singleton cluster/dataset_finalize.sbatch
#
# The reserved batch is filtered out of the list AND refused by export_one, so
# a slide of it reaching this script fails the task rather than the project.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"
LIST="${1:?usage: sbatch --array=1-N%15 cluster/dataset_array.sbatch <slide-list> [tiles] [ds-name] [extra-config.yaml ...]}"
TILES="${2:-150}"
# A dataset name and an optional config stack, so a change to the TEACHER gets
# its own directory. Rebuilding in place would leave the old labels' numbers
# quoted in the docs with no way to reproduce them, and the U-Net folds trained
# on them pointing at a directory that no longer holds what they saw.
DS_NAME="${3:-dataset_v2}"
EXTRA=()
if [ $# -gt 3 ]; then shift 3; EXTRA=("$@"); fi
SLIDE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
[ -n "$SLIDE" ] || { echo "no slide at index $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "slide: $SLIDE"

if [ -n "${SLURM_TMPDIR:-}" ]; then
    t0=$SECONDS
    cp "$SLIDE" "$SLURM_TMPDIR/" && SLIDE="$SLURM_TMPDIR/$(basename "$SLIDE")"
    echo "  staged in $((SECONDS-t0))s"   # minutes here means the cap is too high
fi

cd "$MASHPATH_ROOT"
echo "dataset: $DS_NAME   configs: configs/tuned.yaml ${EXTRA[*]:-}"
time python -c "
import sys
from mashpath.config import MashConfig as Config
from mashpath.features.steatosis.dataset import export_one
stack = ['configs/tuned.yaml'] + sys.argv[4:]
cfg = Config.from_yaml(stack)
df = export_one(sys.argv[1], cfg, sys.argv[2], max_tiles_per_slide=int(sys.argv[3]), seed=0)
print(f'{len(df)} tiles, mean fat {df.fat_fraction.mean()*100:.2f}%')
" "$SLIDE" "$MASHPATH_OUT/$DS_NAME" "$TILES" ${EXTRA[@]+"${EXTRA[@]}"}
