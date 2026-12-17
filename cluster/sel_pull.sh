#!/bin/bash
# Pull the work-field grades from Fir and compare every run against r8.
# Selection only: prints work-field numbers and the gates, never held-back ones.
#   bash cluster/sel_pull.sh            # job status + pull + compare
#   LOCAL=1 bash cluster/sel_pull.sh    # compare what is already pulled
set -uo pipefail
cd "$(dirname "$0")/.."
S=outputs/hitl/floorcal_sel_fir; mkdir -p "$S"
if [[ -z "${LOCAL:-}" ]]; then
  ssh -O check fir 2>/dev/null || { echo "no Fir connection: run 'ssh fir' (Duo) first"; exit 1; }
  echo "== failed jobs"
  ssh fir 'sacct -u $USER -S 2026-12-16T11:00 -n -X -o JobID%20,JobName%16,State%14,Elapsed,NodeList%12 | grep -vE "COMPLETED|RUNNING|PENDING"'
  echo "== queue"
  ssh fir 'squeue -u $USER -o "%.22i %.16j %.3t %.10M %.11l %R"'
  rsync -a fir:/scratch/davidg25/hitl/floorcal_sel/ "$S/" || exit 1
fi
PY=.venv/bin/python
seeds() {  # every seed of arm $1 (suffix $2): X or X_s0, then X_s1
  local out="" f
  for f in "$S/$1$2.pkl" "$S/$1_s0$2.pkl" "$S/$1_s1$2.pkl"; do [[ -f $f ]] && out+="${out:+,}$f"; done
  echo "$out"
}
BASE=$(seeds r8 "")
[[ "$BASE" == *,* ]] || { echo "r8 needs both seeds in $S"; exit 1; }
ARMS=(); CAND=(--cand "r8=$BASE"); PENDING=()
for a in v4 r9lab r9neg r10rev r10auto r11ves r12micro r12add r12addM r12addE r8bf48 r8c384 r8cos; do
  p=$(seeds $a "")
  # one seed against two is not a fair pairing: wait for both
  if [[ "$p" == *,* ]]; then ARMS+=(--arm "$a=$p"); CAND+=(--cand "$a=$p"); else PENDING+=($a); fi
done
for e in r8ens r9negens r10autoens r8ens_tta4 r8ens4 r8bf48ens r8c384ens mix4 mix6 r11vesens r12microens r12addens r12addMens r12addEens r8cosens4; do
  if [[ -f $S/$e.pkl ]]; then CAND+=(--cand "$e=$S/$e.pkl"); else PENDING+=($e); fi
done
t=$(seeds r8 _tta4); [[ "$t" == *,* ]] && CAND+=(--cand "r8_tta4=$t")
echo "== not graded yet (both seeds): ${PENDING[*]:-none}"
(( ${#ARMS[@]} )) && $PY -m mashpath.hitl.arms --set work --base "r8=$BASE" "${ARMS[@]}" --out "$S/arms_work.json"
$PY -m mashpath.hitl.opgrid "${CAND[@]}" | tee "$S/opgrid.txt"
