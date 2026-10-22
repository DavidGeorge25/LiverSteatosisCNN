#!/bin/bash
#SBATCH --job-name=nonliver-ws
#SBATCH --account=def-wangd123
#SBATCH --cpus-per-task=8
#SBATCH --mem=16000M
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/%u/logs/nonliver_%A_%a.out
#SBATCH --error=/scratch/%u/logs/nonliver_%A_%a.out
#
# The non-liver tile filter on WHOLE SLIDES (`mashpath.hitl.nonliver_slides`):
# one slide per array task, every tissue tile, CPU only. Writes
#   $NONLIVER_OUT/<slide>/{nonliver_tiles.csv, nonliver_summary.json, nonliver_montage.png}
#
#   export MASHPATH_ROOT=/scratch/$USER/repo_r2 MASHPATH_OUT=/project/def-wangd123/$USER/outputs
#   sbatch --array=1-$(wc -l < LIST)%15 cluster/nonliver_slides.sbatch LIST
#
# LIST holds one absolute .svs path per line (the slide's parent directory is
# its batch). Before the first submit, put the model and the survey config in
# place (defaults below):
#   $MASHPATH_ROOT/outputs/hitl/nonliver/model_image.json       (from `nonliver_slides fit`)
#   $NONLIVER_OUT/survey.config.yaml                             (the survey's resolved config)
#   $NONLIVER_OUT/survey.csv                                     (optional: its per-slide estimates)
#
# CPU, no GPU: fat is threshold + connected components, the filter's features
# are LBP / GLCM / distance transforms, the model is 300 small trees. One
# Evelyn slide is ~2,000 tiles at ~0.1 s per tile per core, so 8 cores is a
# few minutes; the hour is the 20x margin steatosis_array.sbatch argues for.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"

# ONE THREAD PER WORKER PROCESS (survey_variant.sbatch explains): fir_env.sh
# sets OMP_NUM_THREADS to the allocation, which is right for one process and
# wrong for a ProcessPoolExecutor of 8 -- that would be 64 threads on 8 cores.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
# docs/CLUSTER.md "OPEN: steatosis is ~30x slower in a batch job": the
# suspected cause is glibc mmap-ing and re-faulting every ~1 MB tile array.
# Untested there; harmless here, and this job's tiles/s is a data point.
export MALLOC_MMAP_THRESHOLD_=1073741824
export MALLOC_TRIM_THRESHOLD_=1073741824

LIST="${1:?usage: sbatch --array=1-N cluster/nonliver_slides.sbatch <slide-list-file>}"
SLIDE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
[ -n "$SLIDE" ] || { echo "no slide at index $SLURM_ARRAY_TASK_ID"; exit 1; }
BATCH=$(basename "$(dirname "$SLIDE")")
echo "task $SLURM_ARRAY_TASK_ID -> $SLIDE  (batch: $BATCH)"

OUT="${NONLIVER_OUT:-$MASHPATH_OUT/nonliver_slides}"
MODEL="${NONLIVER_MODEL:-$MASHPATH_ROOT/outputs/hitl/nonliver/model_image.json}"
CONFIG="${NONLIVER_CONFIG:-$OUT/survey.config.yaml}"
SURVEY="${NONLIVER_SURVEY:-$OUT/survey.csv}"
for f in "$MODEL" "$CONFIG"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT"

# Node-local staging (see steatosis.sbatch): every tile is a region read, and
# over Lustre those are the whole cost.
if [ -n "${SLURM_TMPDIR:-}" ]; then
    t0=$SECONDS
    cp "$SLIDE" "$SLURM_TMPDIR/" && SLIDE="$SLURM_TMPDIR/$(basename "$SLIDE")"
    echo "  staged in $((SECONDS-t0))s"
fi

cd "$MASHPATH_ROOT"
SURVEY_ARG=()
[ -f "$SURVEY" ] && SURVEY_ARG=(--survey "$SURVEY")
time python -m mashpath.hitl.nonliver_slides slide \
    --slide "$SLIDE" --batch "$BATCH" \
    --config "$CONFIG" --model "$MODEL" --out "$OUT" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" "${SURVEY_ARG[@]}"
