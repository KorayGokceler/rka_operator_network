#!/bin/bash
# Pack the shards of a dataset into ONE file with precomputed static features, for the UI (one file to download /
# upload to MyDrive/rka/, one catalogue entry, no feature computation at training start). CPU job, ~10-30 min for 240
# large designs (copy ~22 GB + features of every design for each token budget).
#   bash cluster/truba/submit_pack.sh                                   # $SHARD_DIR (large_v1) -> packs/large_v1.h5
#   SHARDS="$DATA_ROOT/large_v1/shards/*.h5 $DATA_ROOT/large2_v1/shards/*.h5" PACK_NAME=large_all \
#       bash cluster/truba/submit_pack.sh                               # several rounds in one file
# PACK_TOKENS (default 4096,8192: the sunum / standart / uzun GPU presets), PACK_PARTITION, PACK_CPUS, PACK_MEM,
# PACK_TIME.  Shards in $HOME (collect.sh backup): SHARDS="$BACKUP_DIR/large_v1/shards/*.h5" EXTRA_BIND=$BACKUP_DIR
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
SHARDS=${SHARDS:-$SHARD_DIR/*.h5}
PACK_NAME=${PACK_NAME:-$TAG}
PACK_OUT=${PACK_OUT:-$DATA_ROOT/packs/$PACK_NAME.h5}
PACK_TOKENS=${PACK_TOKENS:-4096,8192}
PACK_PARTITION=${PACK_PARTITION:-$PARTITION}
PACK_CPUS=${PACK_CPUS:-20}
PACK_MEM=${PACK_MEM:-60G}
PACK_TIME=${PACK_TIME:-0-06:00:00}
LOGS=$(dirname "$PACK_OUT")/logs
[ "${DRY_RUN:-0}" = 1 ] || mkdir -p "$LOGS"
# shellcheck disable=SC2086
n=$( (ls -1 $SHARDS 2>/dev/null || true) | wc -l)
echo "pack: $n files ($SHARDS) -> $PACK_OUT  tokens $PACK_TOKENS  partition $PACK_PARTITION  cpus $PACK_CPUS"
# shellcheck disable=SC2046
SHARDS="$SHARDS" PACK_OUT="$PACK_OUT" PACK_TOKENS="$PACK_TOKENS" EXTRA_BIND="${EXTRA_BIND:-}" \
  $SBATCH_CMD $(sbatch_common "$PACK_PARTITION") --export=ALL -c "$PACK_CPUS" --mem="$PACK_MEM" --time="$PACK_TIME" \
  -o "$LOGS/%x_%j.out" "$TRUBA_DIR/pack.sbatch"
echo "progress: tail -f $LOGS/rka_pack_*.out"
