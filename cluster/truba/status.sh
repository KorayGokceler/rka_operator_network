#!/bin/bash
# Progress of the data generation: finished tasks, shard contents (counts, failures, timing), queue.
#   bash cluster/truba/status.sh            (PROFILE=pilot ... / TEST_PILOT=1 ... for the other tags)
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
echo "$OUT_DIR"
N_ALL=$(n_designs "$MANIFEST_SRC")
N_TASKS=$(( (N_ALL + DESIGNS_PER_TASK - 1) / DESIGNS_PER_TASK ))
if [ "$QUEUE" = 1 ]; then
  echo "designs done: $( (ls "$SHARD_DIR"/shard_d*.h5 2> /dev/null || true) | wc -l) / $N_ALL   core limit $CORE_LIMIT ($CORE_LIMIT_SRC)"
  for c in "$SHARD_DIR"/claims/d*; do [ -d "$c" ] && echo "  running: $(basename "$c")  $(cat "$c/info" 2> /dev/null)"; done
  # cost of the finished designs, from the logs of the worker jobs: "... ok in 812 s = 1.58 core-h, N=..."
  (cat "$LOG_DIR"/queue_*.out 2> /dev/null || true) | awk '/: ok in .* core-h/ {for (i = 1; i <= NF; i++) if ($i ~ /^core-h/) {h += $(i-1); n++}}
    END {if (n) printf "  mean cost %.2f core-h per design (%d designs, %.0f core-h)\n", h / n, n, h}'
fi
DONE=$( (ls "$SHARD_DIR"/task_*.done 2> /dev/null || true) | wc -l)   # no marker yet: ls fails, pipefail must not exit
[ "$QUEUE" = 1 ] || echo "tasks done: $DONE / $N_TASKS   ($N_ALL designs, $DESIGNS_PER_TASK per task)   core limit $CORE_LIMIT ($CORE_LIMIT_SRC)"
# pool workers (submit_datagen.sh run): which task runs where (shards/claims/task_N/info: host partition start)
for c in "$SHARD_DIR"/claims/task_*; do
  [ -d "$c" ] && echo "  running: $(basename "$c")  job $(cat "$c/job" 2> /dev/null)  $(cat "$c/info" 2> /dev/null)"
done
shopt -s nullglob
SHARDS=("$SHARD_DIR"/shard_*.h5)
if [ ${#SHARDS[@]} -gt 0 ]; then
  container_prefix
  "${CX[@]}" python3 -m rka_py.datagen inspect "${SHARDS[@]}" --manifest "${MANIFEST:-$MANIFEST_SRC}" \
    || echo "(shard inspection failed - the live progress below is still valid)"
else
  echo "no shards yet"
fi
# live per-excitation progress of the running solver runs (work/<task>/<design>/<run>.progress.jsonl)
if [ -d "$WORK_ROOT" ]; then
  container_prefix
  "${CX[@]}" python3 -m rka_py.datagen.progress "$WORK_ROOT" || true
fi
if command -v squeue > /dev/null; then
  squeue -u "$USER" -o "%.18i %.10P %.18j %.8T %.10M %.6C %R" || true
fi
# unfinished designs keep their per-frequency result files in work/: the next submit resumes there
if [ "$QUEUE" = 1 ]; then WDIRS=("$WORK_ROOT"/d*); else
WDIRS=("$WORK_ROOT"/*/*)   # nullglob is on: empty when there is nothing yet
fi
echo "design work directories (in progress / pending): ${#WDIRS[@]}"
