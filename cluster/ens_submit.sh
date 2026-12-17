#!/bin/bash
# Grade averaged models (mean probability) on every set, each after its training jobs end.
#   bash cluster/ens_submit.sh "NAME=run1+run2" [after:JOB:JOB] ...
# runs are names under outputs/unet; after: applies to the spec before it
set -euo pipefail
O=/scratch/$USER/outputs/unet; H=/scratch/$USER/hitl; R=/scratch/$USER/repo_r7; cd $R
export MASHPATH_ROOT=$R MASHPATH_OUT=/scratch/$USER/outputs
GRES=${GRES:---gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1}
while (( $# )); do
  name=${1%%=*}; runs=${1#*=}; shift; dep=""
  if [[ "${1:-}" == after:* ]]; then dep="--dependency=afterok:${1#after:}"; shift; fi
  f=$H/sel_runs_ens_$name.txt; echo "$name=$O/${runs//+/+$O/}" > $f
  echo "$name: $(sbatch --parsable $dep --export=ALL $GRES --time=${TIME:-1:30:00} --array=1-1 cluster/floorcal_sel.sbatch $f $H/floorcal_sel)"
done
