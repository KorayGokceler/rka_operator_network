#!/bin/bash
# Send a dataset file from TRUBA straight to a running Colab notebook (no Google Drive):
#   1. Colab: run notebooks/truba_veri_colab.ipynb; it prints the command below with its address and key
#   2. TRUBA, login node:  RKA_COLAB='https://....trycloudflare.com#KEY' bash cluster/truba/send_colab.sh uav2_egitim.h5
# FILE: a name in $DATASET_DIR (default $DATA_ROOT/datasets) or in the shards folder, or a path.  The transfer runs in the background (closing the
# phone / ssh does not stop it); Ctrl-C only closes the display.  Same command again = display, or go on where it was.
# STREAMS (8) parts at a time, PART_MB (32) each (Cloudflare refuses more than 100 MB).
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

send_part() {   # part number -> one PUT, 6 attempts
  local i=$1 sum out k
  sum=$(dd if="$SC_FILE" bs="$SC_PART" skip="$i" count=1 status=none | md5sum | cut -d' ' -f1)
  for k in 1 2 3 4 5 6; do
    if out=$(dd if="$SC_FILE" bs="$SC_PART" skip="$i" count=1 status=none \
             | curl -sS -f -K "$SC_CONF" --max-time 600 -X PUT -H "X-Index: $i" -H "X-MD5: $sum" \
                    -H 'Content-Type: application/octet-stream' -H 'Expect:' --data-binary @- 2>&1); then
      [ $((i % 16)) -ne 0 ] || echo "$(date +%T) $out"
      return 0
    fi
    [ $k = 6 ] || sleep $((k * ${RETRY_S:-15} / 5))
  done
  echo "$(date +%T) part $i: ${out:0:200}"
  return 255                           # xargs stops: ask Colab again before trying the other parts
}

if [ "${1:-}" = --worker ]; then
  SC_CONF=$(mktemp); chmod 600 "$SC_CONF"
  trap 'rm -f "$SC_CONF"' EXIT
  url=${RKA_COLAB%%#*}; key=${RKA_COLAB#*#}
  size=$(stat -Lc %s "$SC_FILE"); mtime=$(stat -Lc %Y "$SC_FILE")
  SC_PART=$(( ${PART_MB:-32} * 1048576 ))
  # address and key in a private file: command lines are visible to every user of the login node
  printf 'url = "%s"\nheader = "X-Key: %s"\nheader = "X-Name: %s"\nheader = "X-Size: %s"\nheader = "X-Mtime: %s"\nheader = "X-Part: %s"\n' \
    "$url/" "$key" "$(basename "$SC_FILE")" "$size" "$mtime" "$SC_PART" > "$SC_CONF"
  export SC_CONF SC_PART SC_FILE
  export -f send_part
  echo "$(date +%T) $(basename "$SC_FILE"): $((size / 1000000)) MB, ${STREAMS:-8} streams"
  prev=-1; stuck=0
  while :; do
    if ! todo=$(curl -sS --max-time 60 -K "$SC_CONF" -w '\n%{http_code}' 2>&1); then todo+=$'\n000'; fi
    code=${todo##*$'\n'}; todo=${todo%$'\n'*}
    if [ "$code" = 200 ]; then
      todo=$(sed '/^$/d' <<< "$todo")
      if [ -z "$todo" ]; then echo "$(date +%T) DONE: the file is complete on Colab"; exit 0; fi
      n=$(wc -l <<< "$todo")
      echo "$(date +%T) $n parts to send"
      xargs -P "${STREAMS:-8}" -I{} bash -c 'send_part {}' <<< "$todo" 2> /dev/null || true
    else
      n=$prev
      echo "$(date +%T) no answer from Colab ($code): ${todo:0:200}"
      case $code in 400 | 403) echo "STOPPED"; exit 1 ;; esac
      sleep "${RETRY_S:-15}"
    fi
    if [ "$n" = "$prev" ]; then stuck=$((stuck + 1)); else stuck=0; fi
    prev=$n
    if [ "$stuck" -ge 5 ]; then
      echo "STOPPED: no progress. Run the Colab cell again and use the command it prints; finished parts are kept."; exit 1
    fi
  done
fi

export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
f=${1:-}
[ -n "$f" ] || { sed -n '2,8p' "$0" >&2; exit 2; }
if [ ! -f "$f" ]; then
  for c in "${DATASET_DIR:-$DATA_ROOT/datasets}/$f" "$DATA_ROOT"/uav2_v1/shards/"$f" "$SHARD_DIR/$f"; do
    if [ -f "$c" ]; then f=$c; break; fi
  done
fi
[ -f "$f" ] || { echo "no such file: $f  (dataset job finished? squeue -u \$USER)" >&2; exit 1; }
SC_FILE=$(readlink -f "$f")
LOG=${SEND_LOG:-$HOME/.rka_send_$(basename "$f").log}
case ${RKA_COLAB:-} in http*#?*) ;; *) echo "RKA_COLAB='https://...#KEY' is missing: copy the command printed by the Colab cell" >&2; exit 2 ;; esac
export SC_FILE RKA_COLAB
exec 9> "$LOG.lock"
if flock -n 9; then                    # the worker keeps the lock (fd 9) while it runs
  : > "$LOG"
  nohup setsid bash "$TRUBA_DIR/send_colab.sh" --worker >> "$LOG" 2>&1 < /dev/null &
else
  echo "already running (to stop it: pkill -u \$USER -f 'send_colab.sh --worker')"
fi
exec 9>&-
echo "runs in the background; Ctrl-C closes only this display. Look again:  tail -f $LOG"
[ "${FOLLOW:-1}" = 1 ] || exit 0
tail -n +1 -f "$LOG" | sed '/DONE:\|STOPPED/q'
