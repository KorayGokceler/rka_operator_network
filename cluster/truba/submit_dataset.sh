#!/bin/bash
# One-file datasets for the UI, made on TRUBA (python -m rka_py.datagen pack | subset, datagen image, CPU job):
#   bash cluster/truba/submit_dataset.sh pack                  # $SHARD_DIR/*.h5 -> $DATASET_DIR/${TAG}_full.h5 (everything)
#   bash cluster/truba/submit_dataset.sh subset NAME [datagen subset options]
#                                                             # $DATASET_DIR/${TAG}_full.h5 -> $DATASET_DIR/NAME.h5
# Examples (PROFILE=large2 -> TAG large2_v1):
#   PROFILE=large2 bash cluster/truba/submit_dataset.sh pack
#   PROFILE=large2 bash cluster/truba/submit_dataset.sh subset l2_s10 --coef stride:10:rotate --eval-coef stride:20
#   PROFILE=large2 bash cluster/truba/submit_dataset.sh subset l2_f5 --freqs 0,2,4,6,8 --coef count:40 --field all
# INPUTS overrides the input files (globs ok, several words), e.g. INPUTS="$DATA_ROOT/large_v1/shards/*.h5
# $DATA_ROOT/large2_v1/shards/*.h5" for pack; for subset any shard / pack file(s).  Other env: DATASET_DIR (default
# $DATA_ROOT/datasets), DS_PARTITION, DS_CPUS, DS_MEM, DS_TIME; inputs in $HOME: EXTRA_BIND=$BACKUP_DIR.
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
mode=${1:-}
shift || true
DATASET_DIR=${DATASET_DIR:-$DATA_ROOT/datasets}
case "$mode" in
  pack)
    name=${TAG}_full
    if [ $# -gt 0 ] && [[ $1 != -* ]]; then name=$1; shift; fi
    INPUTS=${INPUTS:-$SHARD_DIR/*.h5} ;;
  subset)
    if [ $# -eq 0 ] || [[ $1 == -* ]]; then echo "usage: submit_dataset.sh subset NAME [options]" >&2; exit 2; fi
    name=$1; shift
    INPUTS=${INPUTS:-$DATASET_DIR/${TAG}_full.h5} ;;
  *)
    sed -n '2,13p' "$0" >&2; exit 2 ;;
esac
OUT=$DATASET_DIR/${name%.h5}.h5
LOGS=$DATASET_DIR/logs
[ "${DRY_RUN:-0}" = 1 ] || mkdir -p "$LOGS"
DS_ARGS=$(printf '%q ' "$@")
# shellcheck disable=SC2086
n=$( (ls -1d $INPUTS 2>/dev/null || true) | wc -l)
echo "$mode: $n input file(s) ($INPUTS) -> $OUT  ${*:-}"
DS_PARTITION=${DS_PARTITION:-$PARTITION}
# shellcheck disable=SC2046
DS_MODE="$mode" DS_INPUTS="$INPUTS" DS_OUT="$OUT" DS_ARGS="$DS_ARGS" EXTRA_BIND="${EXTRA_BIND:-}" \
  $SBATCH_CMD $(sbatch_common "$DS_PARTITION") --export=ALL -J "rka_ds_$name" -c "${DS_CPUS:-20}" \
  --mem="${DS_MEM:-24G}" --time="${DS_TIME:-0-12:00:00}" -o "$LOGS/%x_%j.out" "$TRUBA_DIR/dataset.sbatch"
echo "progress: tail -f $LOGS/rka_ds_${name}_*.out"
