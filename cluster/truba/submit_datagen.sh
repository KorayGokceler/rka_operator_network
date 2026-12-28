#!/bin/bash
# Submit the data generation of one profile as an array job over its MISSING tasks (re-run to resume: finished tasks
# have a task_NNNNN.done marker and are skipped; unfinished ones continue at the finished frequency of their design).
#
#   bash cluster/truba/submit_datagen.sh prepare             # copy the manifest, build the base mesh (srun debug)
#   bash cluster/truba/submit_datagen.sh run [--dry-run]     # array job over the missing tasks
#   TEST_PILOT=1 bash cluster/truba/submit_datagen.sh run    # pilot of the large profile: 3 designs x 1 frequency x all excitations
#   bash cluster/truba/submit_datagen.sh select sel.json 1   # active-learning round 1 (list of {design_id, frequency_index, excitation_indices})
#   PROFILE=pilot bash cluster/truba/submit_datagen.sh run   # the 18k MoM family
#   CPUS=20 MAX_PARALLEL=8 MEM=32G TIME=2-00:00:00 DESIGNS_PER_TASK=2 bash ...  # any config.sh variable
# `run` goes to a pool of CPU partitions (GEN_PARTITIONS in config.sh, default orfoz:56,hamsi:28,barbun:20): the
# tasks start wherever cores are free.  GEN_PARTITIONS="barbun:40,orfoz:56" changes the pool; PARTITION=barbun gives
# one partition only (the old behaviour).  Re-running while workers are queued or running is safe (claims).
#
# Design queue (QUEUE=1, default for PROFILE=uav1 and uav2; queue.sbatch):
#   PROFILE=uav1 bash cluster/truba/submit_datagen.sh scaling                 # cores per process: a 15 min measurement
#   PROFILE=uav1 bash cluster/truba/submit_datagen.sh pilot                   # 8 train designs, one job; they count
#   PROFILE=uav1 MAX_DESIGNS=256 bash cluster/truba/submit_datagen.sh run     # the first 256 designs of the manifest
#   PROFILE=uav1 MAX_DESIGNS=512 bash cluster/truba/submit_datagen.sh run     # later: 256 more in the same dataset
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
MODE=${1:-run}; shift || true
DRY=0; EXTRA=()
for a in "$@"; do [ "$a" = --dry-run ] && DRY=1 || EXTRA+=("$a"); done
if [ "$DRY" = 1 ]; then export DRY_RUN=1 SBATCH_CMD="$TRUBA_DIR/dry_sbatch.sh"; fi
QPILOT=0
if [ "$MODE" = pilot ] && [[ "${PROFILE:-}" == uav* ]]; then QPILOT=1; MODE=run; fi
if [ "$MODE" = pilot ]; then export TEST_PILOT=1 PROFILE=${PROFILE:-large}; MODE=run; fi
[ "${TEST_PILOT:-0}" = 1 ] && [ "$MODE" = run ] && export GEN_PILOT_SELECTION=1
if [ "${TEST_PILOT:-0}" = 1 ]; then   # one design per task, 3 tasks, shorter limit
  export DESIGNS_PER_TASK=${DESIGNS_PER_TASK:-1} TIME=${TIME:-0-04:00:00} MAX_PARALLEL=${MAX_PARALLEL:-3}
fi
source "$TRUBA_DIR/config.sh"
PILOT_FREQ=${PILOT_FREQ:-4}    # frequency index of the pilot (4 = mid band of the large profile, 12.5 GHz)

ranges() {   # 0 1 2 5 6 9 -> 0-2,5-6,9   (compact --array list)
  local out="" a b x
  a=$1; b=$1; shift
  for x in "$@"; do
    if [ "$x" -eq $(( b + 1 )) ]; then b=$x; else out+="${out:+,}$([ "$a" = "$b" ] && echo "$a" || echo "$a-$b")"; a=$x; b=$x; fi
  done
  out+="${out:+,}$([ "$a" = "$b" ] && echo "$a" || echo "$a-$b")"
  echo "$out"
}

prepare() {
  [ "$DRY" = 1 ] && { echo "[dry-run] would: mkdir $OUT_DIR/{shards,work,logs}, copy $MANIFEST_SRC -> $MANIFEST, build the base mesh in $CACHE_DIR (srun -p debug)"; return; }
  mkdir -p "$SHARD_DIR" "$WORK_ROOT" "$LOG_DIR" "$CACHE_DIR"
  [ -f "$MANIFEST_SRC" ] || { echo "manifest $MANIFEST_SRC not found (python -m rka_py.datagen plan ...)" >&2; exit 1; }
  if [ "$QUEUE" = 1 ]; then cp "$MANIFEST_SRC" "$MANIFEST"; else cp -n "$MANIFEST_SRC" "$MANIFEST"; fi   # queue: finished designs are skipped anyway
  container_prefix
  if [[ "$PROFILE" == uav* ]]; then                          # every design has its own mesh: no base mesh
    local v; v=$("${CX[@]}" rka_solve --version 2> /dev/null | grep -o '[0-9]*\.[0-9]*\.[0-9]*' | head -1 || true)
    case "$v" in
      ""|0.1.*) echo "the image $CONTAINER has rka_solve ${v:-?}; the UAV profile needs 0.2 (8 excitations solved together)." >&2
                echo "rebuild it first:  FORCE=1 bash cluster/truba/setup_env.sh" >&2; exit 1 ;;
    esac
    if [ "$PROFILE" = uav2 ]; then
      local k; k=$( (ls "$MESH_DIR"/d*.npz 2> /dev/null || true) | wc -l)
      echo "ready meshes in $MESH_DIR: $k of $(n_designs "$MANIFEST_SRC") (missing ones are made during the run, ~1 min each)"
    fi
    return 0
  fi
  # base mesh (heals the IGES model, ~25 s; needs the IGES file in $CACHE_DIR or internet to download it)
  srun $(sbatch_common debug) -N 1 -n 1 -c 4 --time=0:30:00 --job-name=rka_base \
    "${CX[@]}" python3 -m rka_py.datagen base --profile "$PROFILE" --cache-dir "$CACHE_DIR" > /dev/null
  if [ "${GEN_PILOT_SELECTION:-0}" = 1 ]; then
    "${CX[@]}" python3 - <<PY
import json
n = json.load(open("$MANIFEST"))["profile"]
ne = (int(round((n["phi_stop"] - n["phi_start"]) / n["phi_step"])) + 1) * len(n["polarizations"])
ds = [d["id"] for d in json.load(open("$MANIFEST"))["designs"]][: ${PILOT_DESIGNS:-3}]
json.dump([{"design_id": d, "frequency_index": $PILOT_FREQ, "excitation_indices": list(range(ne))} for d in ds],
          open("$OUT_DIR/pilot_selection.json", "w"))
print("pilot selection:", ds, "frequency index $PILOT_FREQ,", ne, "excitations")
PY
  fi
}

submit() {
  local n_all n_tasks missing=() t sel_args=()
  n_all=$(n_designs "$MANIFEST_SRC")
  n_tasks=$(( (n_all + DESIGNS_PER_TASK - 1) / DESIGNS_PER_TASK ))
  for ((t = 0; t < n_tasks; t++)); do
    [ -f "$SHARD_DIR/task_$(printf '%05d' "$t").done" ] || missing+=("$t")
  done
  echo "profile $PROFILE  TAG $TAG → $OUT_DIR"
  echo "  $n_all designs, $DESIGNS_PER_TASK per task, $n_tasks tasks, missing: ${#missing[@]}"
  echo "  per task: $CPUS cores ($PARTITION), --mem $MEM, wall $TIME; at most $MAX_PARALLEL tasks = $(( MAX_PARALLEL * CPUS )) cores of $CORE_LIMIT"
  [ ${#missing[@]} -gt 0 ] || { echo "  nothing to submit"; return; }
  # Slurm rejects array indices >= MaxArraySize ("Invalid job array specification"): split the task list into
  # chunks of at most MAX_ARRAY indices; chunk k runs tasks k*MAX_ARRAY ... as indices 0..MAX_ARRAY-1 with
  # TASK_OFFSET=k*MAX_ARRAY, and starts after the previous chunk (afterany) so that MAX_PARALLEL holds overall
  local max_array chunk off idx ARRAY dep="" JID
  max_array=${MAX_ARRAY:-$( (scontrol show config 2> /dev/null || true) | awk '$1 == "MaxArraySize" {print $3}')}
  [[ "$max_array" =~ ^[0-9]+$ ]] && [ "$max_array" -gt 0 ] || max_array=1001
  [ "$DRY" = 1 ] || mkdir -p "$LOG_DIR"
  for ((off = 0; off < n_tasks; off += max_array)); do
    idx=()
    for t in "${missing[@]}"; do
      [ "$t" -ge "$off" ] && [ "$t" -lt $(( off + max_array )) ] && idx+=($(( t - off )))
    done
    [ ${#idx[@]} -gt 0 ] || continue
    ARRAY=$(ranges "${idx[@]}")
    JID=$(TASK_OFFSET=$off $SBATCH_CMD --parsable $(sbatch_common "$PARTITION") -c "$CPUS" --mem="$MEM" -t "$TIME" \
          --array="${ARRAY}%${MAX_PARALLEL}" --job-name="rka_${PROFILE}" ${dep:+--dependency=afterany:$dep} \
          -o "$LOG_DIR/gen_o${off}_%a_%A.out" --export=ALL "$TRUBA_DIR/gen_shard.sbatch")
    echo "  job $JID (tasks $(( off + idx[0] ))-$(( off + idx[${#idx[@]} - 1] )): array $ARRAY + offset $off, <= $MAX_PARALLEL at a time${dep:+, after job $dep})"
    dep=${JID%%;*}
  done
}

submit_pool() {   # one worker array per partition of GEN_PARTITIONS; the workers claim tasks (gen_shard.sbatch)
  local n_all n_tasks missing=() t spec p c m n size idle JID procs any=0 errf
  errf=$(mktemp)
  n_all=$(n_designs "$MANIFEST_SRC")
  n_tasks=$(( (n_all + DESIGNS_PER_TASK - 1) / DESIGNS_PER_TASK ))
  for ((t = 0; t < n_tasks; t++)); do
    [ -f "$SHARD_DIR/task_$(printf '%05d' "$t").done" ] || missing+=("$t")
  done
  procs=${POOL_PROCS:-$DESIGNS_PER_TASK}     # one process per design: the same shard parts on every partition
  echo "profile $PROFILE  TAG $TAG → $OUT_DIR"
  echo "  $n_all designs, $DESIGNS_PER_TASK per task, $n_tasks tasks, missing: ${#missing[@]}"
  echo "  core limit $CORE_LIMIT ($CORE_LIMIT_SRC); pool $GEN_PARTITIONS; $procs processes per task, --mem $MEM, wall $TIME"
  [ ${#missing[@]} -gt 0 ] || { echo "  nothing to submit"; return; }
  [ "$DRY" = 1 ] || mkdir -p "$LOG_DIR" "$SHARD_DIR"
  n=${#missing[@]}
  IFS=, read -ra specs <<< "$GEN_PARTITIONS"
  for spec in "${specs[@]}"; do
    p=${spec%%:*}; c=${spec#*:}; [ "$c" = "$spec" ] && c=$CPUS
    idle="?"
    if [ "$DRY" != 1 ] && command -v sinfo > /dev/null; then
      if [ -z "$(sinfo -h -p "$p" -o %P 2> /dev/null)" ]; then echo "  $p: no such partition, skipped"; continue; fi
      idle=$(sinfo -h -p "$p" -o %C 2> /dev/null | head -1 | cut -d/ -f2)
    fi
    # Every array element counts against the per-user submit limit (QOSMaxSubmitJobPerUserLimit): when SLURM
    # refuses for that reason, submit fewer workers (halving). Any worker may run any task (claims), so a smaller
    # array in a helper partition only means fewer helpers there.
    size=$n
    while :; do
      m=$(( CORE_LIMIT / c )); [ "$m" -ge 1 ] || m=1; [ "$m" -le "$size" ] || m=$size
      if JID=$($SBATCH_CMD --parsable $(sbatch_common "$p") -c "$c" --mem="$MEM" -t "$TIME" --array="0-$(( size - 1 ))%$m" \
            --job-name="rka_${PROFILE}" -o "$LOG_DIR/gen_${p}_%a_%A.out" \
            --export="ALL,POOL=1,PROCS_PER_TASK=$procs" "$TRUBA_DIR/gen_shard.sbatch" 2> "$errf"); then
        cat "$errf" >&2
        echo "  $p: $size workers of $c cores, <= $m at a time (idle cores in $p now: $idle) → job $JID"
        any=1
        break
      elif grep -qi 'MaxSubmit' "$errf" && [ "$size" -gt 1 ]; then
        size=$(( size / 2 ))
        echo "  $p: per-user submit limit reached, retrying with $size workers"
      else
        cat "$errf" >&2
        echo "  $p: sbatch refused the job, skipped" >&2
        break
      fi
    done
  done
  rm -f "$errf"
  [ "$any" = 1 ] || { echo "no partition accepted the workers" >&2; exit 1; }
  echo "  SLURM's core limit holds across the partitions (more workers just wait: AssocGrpCpuLimit)"
}

submit_queue() {   # worker jobs of the design queue on every partition; any mix of running jobs works
  local n_all left spec p c m procs size mem JID any=0 errf idle
  n_all=$(grep -c '"id": "d' "$MANIFEST_SRC"); [ -n "${MAX_DESIGNS:-}" ] && [ "$MAX_DESIGNS" -lt "$n_all" ] && n_all=$MAX_DESIGNS
  left=$(( n_all - $( (ls "$SHARD_DIR"/shard_d*.h5 2> /dev/null || true) | wc -l) ))
  if [ "$QPILOT" = 1 ]; then
    export QUEUE_SPLITS=train MAX_DESIGNS=${PILOT_DESIGNS:-8}; left=$MAX_DESIGNS
    GEN_PARTITIONS=$PARTITION:$CPUS JOB_ROUNDS=1
  fi
  echo "profile $PROFILE  TAG $TAG → $OUT_DIR"
  echo "  design queue: $left of $n_all designs left; ~$PROC_THREADS cores per process; core limit $CORE_LIMIT ($CORE_LIMIT_SRC); wall $TIME"
  [ "$left" -gt 0 ] || { echo "  nothing to submit"; return; }
  [ "$DRY" = 1 ] || mkdir -p "$LOG_DIR" "$SHARD_DIR"
  errf=$(mktemp)
  IFS=, read -ra specs <<< "$GEN_PARTITIONS"
  for spec in "${specs[@]}"; do
    p=${spec%%:*}; c=${spec#*:}; [ "$c" = "$spec" ] && c=$CPUS
    if [ "$DRY" != 1 ] && command -v sinfo > /dev/null && [ -z "$(sinfo -h -p "$p" -o %P 2> /dev/null)" ]; then
      echo "  $p: no such partition, skipped"; continue
    fi
    idle=$( (sinfo -h -p "$p" -o %C 2> /dev/null || true) | head -1 | cut -d/ -f2)
    procs=$(( (c + PROC_THREADS / 2) / PROC_THREADS )); [ "$procs" -ge 1 ] || procs=1
    mem=${MEM:-$(( procs * PROC_MEM_GB ))G}
    m=$(( CORE_LIMIT / c )); [ "$m" -ge 1 ] || m=1
    # enough jobs for the open designs, at most JOB_ROUNDS wall times one after the other (idle ones cancel themselves)
    size=$(( (left + procs - 1) / procs )); [ "$size" -le $(( m * ${JOB_ROUNDS:-3} )) ] || size=$(( m * ${JOB_ROUNDS:-3} ))
    while :; do
      if JID=$($SBATCH_CMD --parsable $(sbatch_common "$p") -c "$c" --mem="$mem" -t "$TIME" --array="0-$(( size - 1 ))%$m" \
            --requeue --open-mode=append --job-name="rka_${PROFILE}" -o "$LOG_DIR/queue_${p}_%A_%a.out" --export=ALL "$TRUBA_DIR/queue.sbatch" 2> "$errf"); then
        cat "$errf" >&2
        echo "  $p: $size jobs of $c cores = $procs processes, --mem $mem, <= $m at a time (idle cores now: ${idle:-?}) → job $JID"
        any=1; break
      elif grep -qi 'MaxSubmit' "$errf" && [ "$size" -gt 1 ]; then
        size=$(( size / 2 )); echo "  $p: per-user submit limit reached, retrying with $size jobs"
      else
        cat "$errf" >&2; echo "  $p: sbatch refused the job, skipped" >&2; break
      fi
    done
  done
  rm -f "$errf"
  [ "$any" = 1 ] || { echo "no partition accepted the jobs" >&2; exit 1; }
}

case "$MODE" in
  scaling)
    prepare
    [ "$DRY" = 1 ] || mkdir -p "$LOG_DIR"
    JID=$($SBATCH_CMD --parsable $(sbatch_common "$PARTITION") -c "$CPUS" --mem="${MEM:-100G}" -t 0-01:30:00 --job-name=rka_scaling \
          -o "$LOG_DIR/scaling_%j.out" --export=ALL "$TRUBA_DIR/scaling.sbatch")
    echo "job $JID; result: cat $LOG_DIR/scaling_*.out" ;;
  prepare) prepare ;;
  run)     prepare
           if [ "$QUEUE" = 1 ]; then submit_queue; exit 0; fi
           if [ -n "$GEN_PARTITIONS" ] && [ -z "$_USER_PARTITION" ] && [ "${TEST_PILOT:-0}" != 1 ]; then submit_pool
           else submit; fi ;;
  select)  # active-learning round: tasks over the designs named in the selection file
    SELFILE=${EXTRA[0]:?usage: submit_datagen.sh select sel.json ROUND}; ROUND=${EXTRA[1]:-1}
    TAG=${TAG}_round$ROUND; OUT_DIR=$DATA_ROOT/$TAG; SHARD_DIR=$OUT_DIR/shards; WORK_ROOT=$OUT_DIR/work; LOG_DIR=$OUT_DIR/logs; MANIFEST=$OUT_DIR/manifest.json
    echo "round $ROUND: selection $SELFILE -> $OUT_DIR/pilot_selection.json, shards of this round go to $SHARD_DIR (merge by design id)"
    [ "$DRY" = 1 ] || { mkdir -p "$OUT_DIR"; cp "$SELFILE" "$OUT_DIR/pilot_selection.json"; }
    export TEST_PILOT=1 TAG ROUND GEN_PILOT_SELECTION=0
    # tasks run over the UNIQUE designs named in the selection (same order as `run --selection`)
    PILOT_DESIGNS=$(grep -o '"design_id": *"[^"]*"' "$SELFILE" | sort -u | wc -l)
    prepare; submit ;;
  *) echo "usage: submit_datagen.sh prepare|run|pilot|scaling|select [--dry-run]" >&2; exit 2 ;;
esac
