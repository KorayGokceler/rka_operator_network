#!/bin/bash
# One worker job of the design queue (submit_datagen.sh with QUEUE=1): the cores of the job are split into processes of
# about PROC_THREADS cores, each pinned to its own cores; every process takes the next free design until none is left or
# the wall time ends (python -m rka_py.datagen run --queue).  No process waits for another, on any partition.
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --job-name=rkaqueue
set -euo pipefail
source "$TRUBA_DIR/config.sh"
command -v module > /dev/null && module purge || true
container_prefix
CORES=${SLURM_CPUS_PER_TASK:-$CPUS}
PROCS=$(( (CORES + PROC_THREADS / 2) / PROC_THREADS )); [ "$PROCS" -ge 1 ] || PROCS=1
echo "job ${SLURM_JOB_ID:-?} on $(hostname) (${SLURM_JOB_PARTITION:-?}): $CORES cores -> $PROCS processes"

cpu_list() {   # cpuset of this shell, expanded: "0-3,8" -> "0 1 2 3 8"
  local spec part a b i out=()
  spec=$(taskset -cp $$ 2> /dev/null | sed 's/.*: //') || return 0
  IFS=, read -ra parts <<< "$spec"
  for part in "${parts[@]}"; do
    part=${part%%:*}
    if [[ $part == *-* ]]; then a=${part%-*}; b=${part#*-}; for ((i = a; i <= b; i++)); do out+=("$i"); done
    elif [ -n "$part" ]; then out+=("$part"); fi
  done
  echo "${out[*]}"
}
read -ra TASK_CPUS <<< "$(command -v taskset > /dev/null && cpu_list || true)"
PIN=0; [ "${#TASK_CPUS[@]}" -ge "$CORES" ] && PIN=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [ "$PIN" = 1 ]; then export OMP_PROC_BIND=close OMP_PLACES=cores
else unset OMP_PROC_BIND OMP_PLACES; echo "no cpuset split possible: thread binding off" >&2; fi

IFS='-:' read -r _d _h _m _s <<< "$TIME"
if [ -z "${_s:-}" ]; then _s=${_m:-0}; _m=${_h:-0}; _h=${_d:-0}; _d=0; fi
BUDGET_H=$(awk -v s="$(( (10#${_d:-0}) * 86400 + (10#${_h:-0}) * 3600 + (10#${_m:-0}) * 60 + (10#${_s:-0}) - TIME_MARGIN_MIN * 60 ))" \
           'BEGIN { printf "%.3f", s / 3600 }')
SEL=()
[ -n "${QUEUE_SPLITS:-}" ] && SEL+=(--splits "$QUEUE_SPLITS")
[ -n "${MAX_DESIGNS:-}" ] && SEL+=(--count "$MAX_DESIGNS")

worker() {   # $1 = process number, $2 = first core, $3 = number of cores
  local attempt rc cmd=()
  [ "$PIN" = 1 ] && cmd=(taskset -c "$(IFS=,; echo "${TASK_CPUS[*]:$2:$3}")")
  for attempt in 1 2 3 4; do   # rc 255 = apptainer itself failed (transient node problem), not python
    rc=0
    OMP_NUM_THREADS=$3 ${cmd[@]+"${cmd[@]}"} "${CX[@]}" python3 -m rka_py.datagen run --manifest "$MANIFEST" --queue "$SHARD_DIR" \
        --work-dir "$WORK_ROOT" --threads "$3" --time-budget-h "$BUDGET_H" --cache-dir "$CACHE_DIR" ${SEL[@]+"${SEL[@]}"} \
        2>&1 | sed -u "s/^/[p$1] /" || rc=${PIPESTATUS[0]}
    [ "$rc" -eq 255 ] && [ "$attempt" -lt 4 ] || return "$rc"
    echo "[p$1] container start failed, retry $attempt/3 in 60 s" >&2
    sleep 60
  done
}
pids=(); first=0
for ((p = 0; p < PROCS; p++)); do
  n=$(( CORES / PROCS + (p < CORES % PROCS ? 1 : 0) ))      # no core stays unused
  worker "$p" "$first" "$n" &
  pids+=($!); first=$(( first + n ))
done
failed=0; pending=0; busy=0
for pid in "${pids[@]}"; do
  rc=0; wait "$pid" || rc=$?
  if [ "$rc" -eq 75 ]; then pending=1; elif [ "$rc" -eq 76 ]; then busy=1; elif [ "$rc" -ne 0 ]; then failed=$rc; fi
done
if [ "$pending" = 0 ] && [ "$busy" = 0 ] && [ "$failed" = 0 ]; then
  echo "$(date -Is) no free design left: cancelling the still pending workers of ${SLURM_JOB_NAME:-?}"
  scancel -u "$USER" -t PENDING -n "${SLURM_JOB_NAME:-none}" 2> /dev/null || true
fi
if [ "$pending" = 1 ]; then      # started designs must go on: this job goes back into the queue (same id, log appended)
  if [ "${SLURM_RESTART_COUNT:-0}" -lt "${MAX_REQUEUE:-8}" ] && scontrol requeue "${SLURM_JOB_ID:-0}" 2> /dev/null; then
    echo "$(date -Is) wall time used up: job requeued"
  else echo "$(date -Is) wall time used up: the queued jobs (or a new submit_datagen.sh run) go on"; fi
fi
exit "$failed"
