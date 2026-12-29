#!/bin/bash
# Send a file from TRUBA to a PRIVATE Hugging Face dataset repository ("rka-veri" of your account); Colab fetches it there.
#   bash cluster/truba/send_hf.sh check                 # can this machine reach Hugging Face?  no account needed
#   bash cluster/truba/send_hf.sh uav2_egitim.h5        # asks for the token once (type Write), then runs as a job
# The same command again shows the progress, or sends what is missing.  It is a `debug` job (4 cores, 1 h at most) because the
# login node stops programs that compute for minutes; WHERE=login runs it there all the same (small files).  Needs the datagen image (python >= 3.10); the
# Hugging Face library goes to a temporary folder in /tmp, nothing is installed in the home directory.
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR

if [ "${1:-}" = --worker ]; then
  ulimit -c 0
  source "$TRUBA_DIR/config.sh"
  LIB=$(mktemp -d /tmp/rka_hf.XXXXXX); trap 'rm -rf "$LIB"' EXIT
  EXTRA_BIND=$(dirname "$SF_FILE"),$LIB${EXTRA_BIND:+,$EXTRA_BIND}
  if [ -n "${HF_PYTHON:-}" ]; then PY=("$HF_PYTHON"); else container_prefix; PY=("${CX[@]}" python3); fi
  echo "$(date +%T) preparing on $(hostname)"
  if ! "${PY[@]}" -m pip install -q --no-cache-dir --disable-pip-version-check --target "$LIB" 'huggingface_hub>=1,<3' > "$LIB.log" 2>&1; then
    tail -n 5 "$LIB.log"; rm -f "$LIB.log"; echo "STOPPED: the Hugging Face library could not be fetched"; exit 1
  fi
  rm -f "$LIB.log"
  HF_TOKEN=$(cat "$HOME/.rka_hf_token"); export HF_TOKEN HF_HOME=$LIB/home HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
  "${PY[@]}" -c 'import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name="__main__")' \
    "$LIB" "$TRUBA_DIR/hf_copy.py" "$SF_FILE" && exit 0
  echo "$(date +%T) STOPPED: give the same command again, the parts already sent are kept"
  exit 1
fi

code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 "${HF_ENDPOINT:-https://huggingface.co}/api/models?limit=1" 2> /dev/null) || code=000
if [ "$code" != 200 ]; then echo "STOPPED: Hugging Face cannot be reached from here ($code)"; exit 1; fi
if [ "${1:-}" = check ]; then echo "OK: Hugging Face can be reached from here"; exit 0; fi

source "$TRUBA_DIR/config.sh"
f=${1:-}
[ -n "$f" ] || { sed -n '2,7p' "$0" >&2; exit 2; }
if [ ! -f "$f" ]; then
  for c in "${DATASET_DIR:-$DATA_ROOT/datasets}/$f" "$DATA_ROOT"/uav2_v1/shards/"$f" "$SHARD_DIR/$f"; do
    if [ -f "$c" ]; then f=$c; break; fi
  done
fi
[ -f "$f" ] || { echo "no such file: $f" >&2; exit 1; }
SF_FILE=$(readlink -f "$f"); export SF_FILE
T=$HOME/.rka_hf_token
if [ ! -s "$T" ]; then
  read -r -s -p "Hugging Face token (hf_...; it is not shown while you paste), then Enter: " tok; echo
  tok=$(tr -d '[:space:]' <<< "$tok")
  case $tok in hf_*) ;; *) echo "this is not a token: it begins with hf_" >&2; exit 2 ;; esac
  (umask 077; printf '%s' "$tok" > "$T"); echo "token received (${#tok} characters), kept in $T, readable only by you"
fi
LOG=${SEND_LOG:-$HOME/.rka_hf_$(basename "$f").log}
if [ "${WHERE:-job}" = job ]; then
  if [ -z "$(squeue -h -u "$USER" -n rka_hf 2> /dev/null)" ]; then
    mkdir -p "$JOB_CWD"
    : > "$LOG"
    # shellcheck disable=SC2046
    $SBATCH_CMD $(sbatch_common debug) --export=ALL -J rka_hf -N 1 -n 1 -c "${HF_CPUS:-4}" --time="${HF_TIME:-1:00:00}" \
      -o "$LOG" --open-mode=append --wrap "bash '$TRUBA_DIR/send_hf.sh' --worker"
    echo "waiting for a node (squeue -u \$USER -n rka_hf)"
  else
    echo "already submitted (to stop it: scancel -u \$USER -n rka_hf)"
  fi
  echo "Ctrl-C closes only this display. Look again:  tail -f $LOG"
  [ "${FOLLOW:-1}" = 1 ] || exit 0
  tail -n +1 -f "$LOG" | sed '/ DONE\|STOPPED/q'
  exit 0
fi
exec 9> "$LOG.lock"
if flock -n 9; then                    # the worker keeps the lock (fd 9) while it runs
  : > "$LOG"
  nohup setsid bash "$TRUBA_DIR/send_hf.sh" --worker >> "$LOG" 2>&1 < /dev/null &
else
  echo "already running (to stop it: pkill -u \$USER -f 'send_hf.sh --worker|hf_copy.py')"
fi
exec 9>&-
echo "runs in the background; Ctrl-C closes only this display. Look again:  tail -f $LOG"
[ "${FOLLOW:-1}" = 1 ] || exit 0
tail -n +1 -f "$LOG" | sed '/ DONE\|STOPPED/q'
