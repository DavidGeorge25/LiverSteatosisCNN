#!/bin/bash
#SBATCH --job-name=mash-ds-resume
#SBATCH --account=def-wangd123
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=1:00:00
# One hour, not three. A whole-node request only starts when a whole node frees
# up, and on a cluster with 3 idle nodes out of ~300 that wait is decided by
# backfill -- the scheduler slots short jobs into gaps it is holding open for
# bigger ones. Asking for three hours to do twenty minutes of work makes the
# job ineligible for most of those gaps, so the reservation length costs queue
# time rather than buying safety.
#SBATCH --output=/scratch/%u/logs/dsresume_%j.out
#SBATCH --error=/scratch/%u/logs/dsresume_%j.out
#
# Finish an export that stopped part way, on ONE exclusive node instead of an
# array of small tasks.
#
#   sbatch cluster/dataset_resume.sbatch <slide-list> <tiles> <ds-name> [cfg...]
#
# WHY NOT THE ARRAY. `dataset_array.sbatch` asks for 2 cores a task, which puts
# it on SHARED by-core nodes. Measured 2026-09-18: fifteen of those tasks
# landed on one node that was already at 184 of 192 CPUs and 761 of 768 GB
# across nine other users, and the export went from ~40 s a slide to 25+
# minutes with stretches of zero completions. The array shape is right when the
# cluster is quiet and wrong when it is not, and you cannot tell which you have
# until you are in it.
#
# One exclusive node removes the question. The same workload as a 32-worker
# pool on a node nobody else is on: the nine-batch survey, which had been dying
# at its six-hour wall, finished all 260 slides in 75 seconds under exactly
# this shape.
#
# IT RESUMES. `export_one` writes one manifest fragment per slide and
# re-exports nothing, so this skips whatever is already in manifest_parts/.
# Safe to run repeatedly; `finalize_flat_dataset` refuses until all of them are
# present.
set -euo pipefail
source "${MASHPATH_ROOT:-/scratch/$USER/mashpath}/cluster/fir_env.sh"
mkdir -p "/scratch/$USER/logs"

# ONE THREAD PER WORKER. fir_env.sh sets OMP_NUM_THREADS to
# ${SLURM_CPUS_PER_TASK}, which is correct for one process calling threaded
# BLAS and wrong for a process pool -- each of the 32 workers would then be
# entitled to 32 OpenMP threads of its own. Measured with it unset: workers at
# 1455% CPU each, fourteen threads apiece, and the run crawling. This workload
# is memory-bound, so the extra threads buy nothing and cost cache.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1

LIST="${1:?usage: sbatch cluster/dataset_resume.sbatch <slide-list> [tiles] [ds] [cfg...]}"
TILES="${2:-150}"
DS_NAME="${3:-dataset_v2}"
EXTRA=()
if [ $# -gt 3 ]; then shift 3; EXTRA=("$@"); fi

cd "$MASHPATH_ROOT"
echo "list:    $LIST ($(wc -l < "$LIST") slides)"
echo "dataset: $DS_NAME"
echo "configs: configs/tuned.yaml ${EXTRA[*]:-}"

python - "$LIST" "$MASHPATH_OUT/$DS_NAME" "$TILES" ${EXTRA[@]+"${EXTRA[@]}"} <<'PY'
import sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from mashpath.config import MashConfig as Config
from mashpath.features.steatosis.dataset import export_one

list_path, out, tiles = sys.argv[1], sys.argv[2], int(sys.argv[3])
stack = ["configs/tuned.yaml"] + sys.argv[4:]

wanted = [ln.strip() for ln in open(list_path) if ln.strip()]
done = {p.stem for p in (Path(out) / "manifest_parts").glob("*.csv")}
todo = [s for s in wanted if Path(s).stem not in done]
print(f"{len(wanted)} wanted, {len(done)} already exported, {len(todo)} to do",
      flush=True)
if not todo:
    raise SystemExit(0)


def _one(path):
    cfg = Config.from_yaml(stack)
    try:
        df = export_one(path, cfg, out, max_tiles_per_slide=tiles, seed=0)
        return path, len(df), float(df.fat_fraction.mean()), None
    except Exception as exc:                      # one bad slide, not the run
        return path, 0, 0.0, f"{type(exc).__name__}: {exc}"


t0 = time.time()
failed = []
with ProcessPoolExecutor(max_workers=int(__import__("os").environ.get(
        "SLURM_CPUS_PER_TASK", 8))) as pool:
    futs = {pool.submit(_one, s): s for s in todo}
    for i, f in enumerate(as_completed(futs), 1):
        path, n, fat, err = f.result()
        stem = Path(path).stem
        if err:
            failed.append(stem)
            print(f"  [{i}/{len(todo)}] {stem:<28} FAILED {err}", flush=True)
        else:
            print(f"  [{i}/{len(todo)}] {stem:<28} {n} tiles, "
                  f"mean fat {fat*100:.2f}%", flush=True)

print(f"\n{len(todo) - len(failed)}/{len(todo)} exported in "
      f"{time.time() - t0:.0f}s", flush=True)
if failed:
    print("failed: " + ", ".join(failed), flush=True)
    raise SystemExit(1)
PY
