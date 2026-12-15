#!/bin/bash
# Submit an architecture sweep (surrogate/configs/sweeps/*.yaml) as a GPU job array: one variant per GPU.
#   bash cluster/truba/submit_sweep.sh                                   # arch_v1, all variants, on $GPU_PARTITION
#   SWEEP=surrogate/configs/sweeps/arch_v1.yaml ONLY="anchor galerkin" SEEDS="0 1 2" OVERRIDES="train.max_steps=30000" \
#       bash cluster/truba/submit_sweep.sh                               # stage 2: best variants, 3 seeds, longer
#   SUMMARY=1 bash cluster/truba/submit_sweep.sh                         # only rebuild results.md (login node, seconds)
# Check the GPU partitions and their per-GPU core rules first: `sinfo -o "%P %G %c %m %l" | grep -i cuda` and the TRUBA
# docs ("Kuyruk Bilgisi"); set GPU_PARTITION / GPU_CPUS / GPU_MEM / GPU_TIME accordingly.
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
SWEEP=${SWEEP:-surrogate/configs/sweeps/arch_v1.yaml}
case "$SWEEP" in /*) ;; *) SWEEP=$REPO_DIR/$SWEEP ;; esac
SWEEP_NAME=$(basename "$SWEEP" .yaml)
SHARDS=${SHARDS:-$SHARD_DIR/*.h5}
SWEEP_OUT=${SWEEP_OUT:-$DATA_ROOT/sweeps/$SWEEP_NAME}
mkdir -p "$SWEEP_OUT/logs" 2>/dev/null || [ "${DRY_RUN:-0}" = 1 ]
CXT=("$APPTAINER" exec --env "PYTHONPATH=$REPO_DIR/surrogate" --bind "$REPO_DIR,$DATA_ROOT" --pwd "$REPO_DIR" "$TRAIN_CONTAINER")
if [ "${SUMMARY:-0}" = 1 ]; then
  "${CXT[@]}" python -m rka_surrogate.sweep --sweep "$SWEEP" --out "$SWEEP_OUT" --summary-only
  exit 0
fi
VARIANTS=${ONLY:-$("${CXT[@]}" python -m rka_surrogate.sweep --sweep "$SWEEP" --names)}
read -r -a NAMES <<< "$VARIANTS"
N=${#NAMES[@]}
echo "sweep $SWEEP_NAME: $N variants (${NAMES[*]}) -> $SWEEP_OUT"
echo "shards: $SHARDS   partition: $GPU_PARTITION  cpus/gpu: $GPU_CPUS  mem: $GPU_MEM  time: $GPU_TIME  at once: $GPU_PARALLEL"
# shellcheck disable=SC2046
VARIANTS="$VARIANTS" SWEEP="$SWEEP" SHARDS="$SHARDS" SWEEP_OUT="$SWEEP_OUT" SEEDS="${SEEDS:-}" OVERRIDES="${OVERRIDES:-}" \
  $SBATCH_CMD $(sbatch_common "$GPU_PARTITION") --export=ALL --gres=gpu:1 -c "$GPU_CPUS" --mem="$GPU_MEM" --time="$GPU_TIME" \
  --array="0-$(( N - 1 ))%$GPU_PARALLEL" -o "$SWEEP_OUT/logs/%x_%a_%A.out" "$TRUBA_DIR/sweep.sbatch"
echo "progress: tail -f $SWEEP_OUT/logs/*.out ; table when done: SUMMARY=1 bash cluster/truba/submit_sweep.sh"
