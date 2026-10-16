#!/bin/bash
#SBATCH --job-name=mash-survey
#SBATCH --account=def-wangd123
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/%u/logs/survey_%j.out
#SBATCH --error=/scratch/%u/logs/survey_%j.out
#
# The nine-batch survey under one or more named config stacks, so two detector
# variants can be compared on all 260 slides rather than on the 51 that happen
# to sit on a laptop.
#
#   sbatch cluster/survey_variant.sbatch \
#       base: \
#       vessel:configs/vessel.yaml \
#       cap:configs/hepatocyte_cap.yaml \
#       both:configs/vessel.yaml,configs/hepatocyte_cap.yaml
#
# Each argument is TAG:comma-separated-overlays. Variants run SEQUENTIALLY in
# one job -- see the worker note below for why that is not just tidiness.
#
# NO GPU. Steatosis is classical CV end to end -- threshold, morphology,
# regionprops -- and cannot use one; see cluster/README.md.
#
# --exclusive IS THE LOAD-BEARING FLAG. Ask for a few cores and SLURM places
# this on a SHARED by-core node, where other users' memory-bound work slows it
# by orders of magnitude. Measured on 2026-09-18, same code, same 260 slides:
#
#   shared node (fc30554, 184/192 CPUs and 761/768 GB allocated across nine
#     users):  77 slides in SIX HOURS, then killed by its own wall clock
#   exclusive node:  27 slides in 29 seconds
#
# The same slide that the shared-node job sat on for 50 minutes runs through
# `survey_slide` in 6.1 s when nothing is competing.
#
# WHY THIS IS SO EASY TO MISDIAGNOSE, having done it twice. Every symptom
# points at the code: the process is state R at 100% of its own core, read_bytes
# is 0, and the progress count stalls at a repeatable-looking number (77/260 on
# two separate runs, which is simply where the largest slides sit in the
# ordering). `signal.alarm` cannot interrupt it, because handlers only run
# between bytecode instructions and the work is inside C extensions -- so a
# watchdog "never firing" reads as a hang when it only means the tool is blind.
# Two attempts to PROFILE the slowness were themselves killed by it.
#
# The diagnostic is `sinfo -N -o "%.12N %.9T %.5c %.10e %.8O"`, not a profiler.
# If nodes are idle at load 0.00 while your job crawls, it is placement.
#
# Do not "fix" this by raising the worker count on a shared node; that adds to
# the contention. Take the whole node or wait for one.
#
# The reserved batch (2025-03-28_Celina, which carries R22-354) is surveyed
# too, and that is deliberate even though training must never touch it. The
# chow/NASH contrast on those eight animals is the only measurement in the
# project that is not the detector grading its own homework, so a detector
# change that quietly flattened it would otherwise stay invisible. Surveying is
# not fitting: nothing about the parameters is chosen from what comes back.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"

# ONE THREAD PER WORKER, and this must come AFTER fir_env.sh, which sets
#     export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# That is right for a single-process job with threaded BLAS underneath it. It
# is wrong here: `run_survey` gets its parallelism from a ProcessPoolExecutor,
# so every one of the N worker PROCESSES inherits permission to spawn N OpenMP
# threads of its own. At --cpus-per-task=32 that is up to 32 x 32 = 1024
# threads on 192 cores.
#
# Measured on 2026-09-18 with the oversubscription in place: worker processes
# sat at 1400% CPU each -- fourteen threads apiece -- and the run crawled. The
# threads are not doing useful work; this is memory-bound code, so extra
# threads only multiply cache pressure.
#
# `mashpath/core/__init__.py` already pins OpenCV for the same reason. These
# four are the libraries it cannot reach.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1

[ $# -gt 0 ] || { echo "usage: sbatch $0 TAG[:overlay.yaml,...] [TAG:...]"; exit 1; }

cd "$MASHPATH_ROOT"

# NOT `GROUPS`. That is a bash special variable holding the current user's
# numeric group IDs; assigning to it is silently discarded, the array comes
# back as (3163322 6117599 ...) and the survey then dies on "the following
# arguments are required: --group", which reads like a typo rather than a name
# collision.
GROUP_ARGS=()
for d in "$MASHPATH_SLIDES"/*/; do
    [ -d "$d" ] || continue
    GROUP_ARGS+=(--group "$(basename "$d")=$d")
done
[ ${#GROUP_ARGS[@]} -gt 0 ] || { echo "no slide dirs under $MASHPATH_SLIDES"; exit 1; }
echo "groups: $((${#GROUP_ARGS[@]} / 2)) cohorts"

FAILED=0
for spec in "$@"; do
    TAG="${spec%%:*}"
    OVERLAYS="${spec#*:}"
    [ "$OVERLAYS" = "$spec" ] && OVERLAYS=""

    ARGS=(--config configs/tuned.yaml)
    if [ -n "$OVERLAYS" ]; then
        IFS=',' read -ra parts <<< "$OVERLAYS"
        for c in "${parts[@]}"; do [ -n "$c" ] && ARGS+=(--config "$c"); done
    fi

    echo
    echo "=============================================================="
    echo "variant: $TAG    ${ARGS[*]}"
    echo "=============================================================="

    # Retried, because Lustre on this cluster intermittently returns
    #   BrokenPipeError: [Errno 108] Cannot send after transport endpoint
    #   shutdown
    # from a plain os.stat on a slide file. It is a client-side hiccup, not a
    # missing file: the same path reads fine seconds later. Observed killing a
    # survey three seconds in, which costs the whole variant for a fault that
    # clears by itself.
    ok=0
    for attempt in 1 2 3; do
        if time python -m mashpath.cli survey \
                "${GROUP_ARGS[@]}" "${ARGS[@]}" \
                --tiles 60 --workers "${SLURM_CPUS_PER_TASK:-8}" \
                --out "$MASHPATH_OUT/survey_9batches_$TAG.csv"; then
            echo "survey_9batches_$TAG.csv written on attempt $attempt"
            ok=1
            break
        fi
        echo "attempt $attempt failed; retrying in 30s"
        sleep 30
    done
    [ "$ok" = "1" ] || { echo "variant $TAG failed three times"; FAILED=1; }
done

exit $FAILED
