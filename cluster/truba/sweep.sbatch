#!/bin/bash
# One variant of an architecture sweep on one GPU (array task i -> i-th name of $VARIANTS). Submitted by submit_sweep.sh.
# Restartable: rka_surrogate.sweep skips finished runs and resumes interrupted ones from last.ckpt -> just resubmit.
#SBATCH -J rka_sweep
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
source "${TRUBA_DIR:?}/config.sh"
read -r -a NAMES <<< "${VARIANTS:?}"
V=${NAMES[${SLURM_ARRAY_TASK_ID:-0}]}
echo "[sweep] $(date -Is) host=$(hostname) variant=$V gpu=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
# shellcheck disable=SC2086
"$APPTAINER" exec --nv --env "PYTHONPATH=$REPO_DIR/surrogate:$REPO_DIR/python" --bind "$REPO_DIR,$DATA_ROOT" \
  --pwd "$REPO_DIR" "$TRAIN_CONTAINER" \
  python -m rka_surrogate.sweep --sweep "$SWEEP" --shards "$SHARDS" --out "$SWEEP_OUT" --only "$V" --device cuda \
  ${SEEDS:+--seeds $SEEDS} \
  --override "data.cache_dir=$SWEEP_OUT/feature_cache" "data.num_workers=${NUM_WORKERS:-0}" $OVERRIDES
