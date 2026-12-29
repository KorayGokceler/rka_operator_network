#!/bin/bash
# Send a file from TRUBA straight to Google Drive; no Colab machine has to stay open:
#   1. Colab: run notebooks/truba_drive.ipynb once (a few seconds); it opens an upload place in MyDrive/rka and prints:
#   2. TRUBA, login node:  RKA_DRIVE='https://www.googleapis.com/upload/...' bash cluster/truba/send_drive.sh uav2_egitim.h5
# FILE: a name in $DATASET_DIR (default $DATA_ROOT/datasets) or in the shards folder, or a path.  Runs in the background
# (closing the phone / ssh does not stop it); Ctrl-C only closes the display.  After a cut the same command goes on where
# it was (the address is valid for a week), or without it:  bash cluster/truba/send_drive.sh uav2_egitim.h5  (the address is
# kept in a private file; else the last one in the shell history is used).  PART_MB (128): size of one request.
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
say() { echo "$(date +%T) $*"; }

if [ "${1:-}" = --worker ]; then
  W=$(mktemp -d); chmod 700 "$W"; trap 'rm -rf "$W"' EXIT
  printf 'url = "%s"\n' "$RKA_DRIVE" > "$W/conf"      # not on the command line: every user of the node sees those
  size=$(stat -Lc %s "$SF_FILE"); part=$(( ${PART_MB:-128} * 1048576 ))
  say "$(basename "$SF_FILE"): $((size / 1000000)) MB"
  (md5sum < "$SF_FILE" | cut -d' ' -f1 > "$W/md5.tmp"; mv "$W/md5.tmp" "$W/md5") &
  # one request; sets code; the headers and the answer are in $W/head, $W/body
  put() { code=$(curl -sS -K "$W/conf" -X PUT -D "$W/head" -o "$W/body" -w '%{http_code}' -H 'Expect:' "$@" 2> "$W/err") || code=000; }
  off=-1; bad=0; first=-1; t0=$(date +%s); limited=0
  while :; do
    if [ "$off" -lt 0 ]; then                         # ask Drive how much it has
      put --max-time 60 -H "Content-Range: bytes */$size" --data-binary ''
    else
      n=$(( size - off < part ? size - off : part ))
      code=$(dd if="$SF_FILE" bs=4M iflag=skip_bytes,count_bytes,fullblock skip="$off" count="$n" status=none \
             | { put --max-time 1800 -H "Content-Range: bytes $off-$((off + n - 1))/$size" \
                     -H 'Content-Type: application/octet-stream' --data-binary @-; echo "$code"; })
    fi
    case $code in
      200 | 201)
        say "all parts sent, comparing checksums"
        wait
        there=$(sed -n 's/.*"md5Checksum" *: *"\([0-9a-f]*\)".*/\1/p' "$W/body")
        if [ -z "$there" ]; then say "DONE (Drive gave no checksum): the file is on Google Drive"; exit 0; fi
        if [ "$there" = "$(cat "$W/md5")" ]; then say "DONE: the file is on Google Drive, checksum equal"; exit 0; fi
        say "STOPPED: checksum differs, delete the file on Drive and send it again"; exit 1 ;;
      308)
        r=$(tr -d '\r' < "$W/head" | sed -n 's/^[Rr]ange: *bytes=0-\([0-9]*\)$/\1/p' | tail -n 1)
        new=$(( ${r:--1} + 1 ))
        if [ "$new" -gt "$off" ]; then bad=0; else bad=$((bad + 1)); fi
        off=$new
        [ "$first" -ge 0 ] || first=$off
        s=$(( $(date +%s) - t0 )); rate=$(( (off - first) / (s > 0 ? s : 1) ))
        eta=; [ "$rate" -eq 0 ] || eta=", ~$(( (size - off) / rate / 60 )) min left"
        say "$((off / 1000000)) / $((size / 1000000)) MB, $((100 * off / size)) %, $((rate / 1000000)) MB/s$eta" ;;
      400 | 401 | 403 | 404 | 410)
        if grep -q -i 'ratelimit' "$W/body" 2> /dev/null; then     # Google asks to wait: say why, try for ~3 hours
          # the limit counts the requests of ALL Colab users per minute: come back about every minute, not in step
          # half as many requests: send the same part again without asking first; ask only every third time
          limited=$((limited + 1)); [ $((limited % 3)) -ne 0 ] || off=-1
          w=$(( limited < 5 ? limited : 5 )); w=$(( w * ${RETRY_S:-10} + (${RETRY_S:-10} ? RANDOM % 20 : 0) ))
          say "Google: too many requests ($code), next try in $w s: $(tr -s ' \n' ' ' < "$W/body" | cut -c1-${ERR_CHARS:-600})"
          ERR_CHARS=120
          [ "$limited" -lt "${LIMIT_TRIES:-180}" ] || { say "STOPPED: Google still refuses; give the same command again later, it goes on where it was"; exit 1; }
          sleep "$w"
        else
          say "$(tr '\n' ' ' < "$W/body" | cut -c1-300)"
          grep -q -i 'storageQuota' "$W/body" && say "no space left on Google Drive"
          say "STOPPED ($code): run the Colab cell again and use the new command"; exit 1
        fi ;;
      *) bad=$((bad + 1)); say "no answer from Drive ($code) $(head -c 200 "$W/err")"; off=-1 ;;
    esac
    [ "$bad" -lt 10 ] || { say "STOPPED: no progress; give the same command again later, it goes on where it was"; exit 1; }
    [ "$bad" -eq 0 ] || sleep $(( bad * ${RETRY_S:-10} ))
  done
fi

export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
f=${1:-}
[ -n "$f" ] || { sed -n '2,9p' "$0" >&2; exit 2; }
if [ ! -f "$f" ]; then
  for c in "${DATASET_DIR:-$DATA_ROOT/datasets}/$f" "$DATA_ROOT"/uav2_v1/shards/"$f" "$SHARD_DIR/$f"; do
    if [ -f "$c" ]; then f=$c; break; fi
  done
fi
[ -f "$f" ] || { echo "no such file: $f  (dataset job finished? squeue -u \$USER)" >&2; exit 1; }
SF_FILE=$(readlink -f "$f")
LOG=${SEND_LOG:-$HOME/.rka_drive_$(basename "$f").log}
URL_FILE=$HOME/.rka_drive_$(basename "$f").url
if [ -z "${RKA_DRIVE:-}" ] && [ -s "$URL_FILE" ]; then RKA_DRIVE=$(cat "$URL_FILE"); echo "using the address kept from the last run"; fi
if [ -z "${RKA_DRIVE:-}" ] && [ -r "$HOME/.bash_history" ]; then
  RKA_DRIVE=$(grep -aF "send_drive.sh $(basename "$f")" "$HOME/.bash_history" | sed -n "s/.*RKA_DRIVE='\(http[^']*\)'.*/\1/p" | tail -n 1) || true
  [ -z "$RKA_DRIVE" ] || echo "using the last address in the shell history"
fi
case ${RKA_DRIVE:-} in http*) ;; *) echo "RKA_DRIVE='https://...' is missing: copy the command printed by the Colab cell" >&2; exit 2 ;; esac
export SF_FILE RKA_DRIVE
exec 9> "$LOG.lock"
if flock -n 9; then                    # the worker keeps the lock (fd 9) while it runs
  : > "$LOG"
  (umask 077; rm -f "$URL_FILE"; printf '%s\n' "$RKA_DRIVE" > "$URL_FILE")
  nohup setsid bash "$TRUBA_DIR/send_drive.sh" --worker >> "$LOG" 2>&1 < /dev/null &
else
  echo "already running (to stop it: pkill -u \$USER -f 'send_drive.sh --worker')"
fi
exec 9>&-
echo "runs in the background; Ctrl-C closes only this display. Look again:  tail -f $LOG"
[ "${FOLLOW:-1}" = 1 ] || exit 0
tail -n +1 -f "$LOG" | sed '/ DONE\| STOPPED/q'
