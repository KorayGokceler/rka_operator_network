#!/bin/bash
# One array task = DESIGNS_PER_TASK consecutive designs of the manifest -> one append-only, resumable shard.
# Submitted by submit_datagen.sh (partition / cores / memory / time / array come from config.sh there).
# Env from sbatch --export=ALL: TRUBA_DIR, PROFILE, TAG, ... (anything overriding config.sh).
# Python and rka_solve run inside the Apptainer image (rka.def): container_prefix in config.sh.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --job-name=rkagen
set -euo pipefail
source "$TRUBA_DIR/config.sh"
command -v module > /dev/null && module purge || true      # no host modules leaking into the container
container_prefix
echo "SLURM_JOB_ID ${SLURM_JOB_ID:-?}  SLURM_NODELIST ${SLURM_NODELIST:-?}  task ${SLURM_ARRAY_TASK_ID:-?}"

# array index + TASK_OFFSET: submit_datagen.sh splits long task lists into arrays of at most MaxArraySize indices
TASK=$(( ${SLURM_ARRAY_TASK_ID:?run as an array job} + ${TASK_OFFSET:-0} ))
N_ALL=$(n_designs "$MANIFEST")
START=$(( TASK * DESIGNS_PER_TASK ))
COUNT=$(( N_ALL - START )); [ "$COUNT" -gt "$DESIGNS_PER_TASK" ] && COUNT=$DESIGNS_PER_TASK
[ "$COUNT" -gt 0 ] || { echo "task $TASK is past the last design ($N_ALL), nothing to do"; exit 0; }
DONE=$SHARD_DIR/task_$(printf '%05d' "$TASK").done
[ -f "$DONE" ] && { echo "task $TASK already done"; exit 0; }
mkdir -p "$SHARD_DIR" "$WORK_ROOT" "$LOG_DIR"

CORES=${SLURM_CPUS_PER_TASK:-$CPUS}
THREADS=$(( CORES / PROCS_PER_TASK )); [ "$THREADS" -ge 1 ] || THREADS=1
# the solver's OpenMP threads = cores of the process; one BLAS thread outside the solver
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores PYTHONUNBUFFERED=1

# wall-time budget of the datagen process (hours): TIME (D-HH:MM:SS) minus the margin; no solver run is started
# that cannot finish, the design stays pending and the next submission resumes at the finished frequency
IFS='-:' read -r _d _h _m _s <<< "$TIME"
if [ -z "${_s:-}" ]; then _s=${_m:-0}; _m=${_h:-0}; _h=${_d:-0}; _d=0; fi
BUDGET_S=$(( (10#${_d:-0}) * 86400 + (10#${_h:-0}) * 3600 + (10#${_m:-0}) * 60 + (10#${_s:-0}) - TIME_MARGIN_MIN * 60 ))
BUDGET_H=$(awk -v s="$BUDGET_S" 'BEGIN { printf "%.3f", s / 3600 }')

SEL=()
[ "$TEST_PILOT" = 1 ] && SEL=(--selection "$OUT_DIR/pilot_selection.json")
PER=$(( (COUNT + PROCS_PER_TASK - 1) / PROCS_PER_TASK ))
# Apptainer itself can fail on a node with a transient problem (e.g. "Couldn't determine user account information:
# unknown userid" when the node's user lookup hiccups): it exits 255 before python starts. Retry those few times;
# python's own exit codes (0, 75 = budget, 1/2 = errors) are returned as they are.
run_part() {
  local attempt rc
  for attempt in 1 2 3 4; do
    "${CX[@]}" python3 -m rka_py.datagen run "$@"
    rc=$?
    if [ "$rc" -ne 255 ] || [ "$attempt" -eq 4 ]; then return "$rc"; fi
    echo "$(date -Is) task $TASK: container start failed (rc=255) on $(hostname), retry $attempt/3 in 60 s" >&2
    sleep 60
  done
}
pids=(); outs=()
for ((p = 0; p < PROCS_PER_TASK; p++)); do
  s=$(( START + p * PER )); c=$PER
  [ $(( p * PER )) -ge "$COUNT" ] && break
  [ $(( p * PER + c )) -gt "$COUNT" ] && c=$(( COUNT - p * PER ))
  out=$(printf '%s/shard_%05d_p%d.h5' "$SHARD_DIR" "$TASK" "$p")
  echo "$(date -Is) task $TASK part $p: designs $s … $(( s + c - 1 )) of $N_ALL on $(hostname), $THREADS threads, budget ${BUDGET_H} h → $out"
  run_part --manifest "$MANIFEST" --cache-dir "$CACHE_DIR" \
      --out "$out" --start "$s" --count "$c" --threads "$THREADS" --work-dir "$WORK_ROOT/t${TASK}_p$p" \
      --time-budget-h "$BUDGET_H" --round "${ROUND:-0}" ${SEL[@]+"${SEL[@]}"} &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [ "$rc" -eq 0 ]; then
  touch "$DONE"
  echo "$(date -Is) task $TASK complete"
elif [ "$rc" -eq 75 ]; then
  echo "$(date -Is) task $TASK: wall-time budget used up, designs pending - re-run submit_datagen.sh to resume" >&2
  exit 0
else
  echo "$(date -Is) task $TASK FAILED rc=$rc" >&2
  exit "$rc"
fi
