#!/bin/bash
# One-time: build the training image $TRAIN_CONTAINER (default ~/containers/rka_train.sif) from train.def on a debug node,
# then check it. Same rules as setup_env.sh (no pip under /arf, nothing heavy on the login node).
#   bash cluster/truba/setup_train_env.sh            # build if missing, then check   (~10 min, needs internet: docker pull + pip)
#   FORCE=1 bash cluster/truba/setup_train_env.sh    # rebuild
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
FORCE=${FORCE:-0}
mkdir -p "$(dirname "$TRAIN_CONTAINER")"
if [ "$FORCE" = 1 ] || [ ! -f "$TRAIN_CONTAINER" ]; then
  cache=${APPTAINER_CACHEDIR:-/arf/scratch/$USER/apptainer_cache}
  mkdir -p "$cache" "$JOB_CWD"
  echo "building $TRAIN_CONTAINER on a debug node ..."
  srun $(sbatch_common debug) -N 1 -n 1 -c 4 --time=1:00:00 --job-name=rka_tbuild \
    env APPTAINER_CACHEDIR="$cache" APPTAINER_TMPDIR="/tmp/$USER-apptainer" bash -c \
    "mkdir -p /tmp/$USER-apptainer && cd '$REPO_DIR' && '$APPTAINER' build --fakeroot --force '$TRAIN_CONTAINER.tmp' cluster/truba/train.def"
  mv "$TRAIN_CONTAINER.tmp" "$TRAIN_CONTAINER"
else
  echo "image exists: $TRAIN_CONTAINER (FORCE=1 rebuilds)"
fi
# CPU-only check (no GPU needed): imports + the model unit tests that do not need rka_solve
srun $(sbatch_common debug) -N 1 -n 1 -c 4 --time=0:20:00 --job-name=rka_tcheck \
  "$APPTAINER" exec --env "PYTHONPATH=$REPO_DIR/surrogate" --bind "$REPO_DIR" --pwd "$REPO_DIR/surrogate" "$TRAIN_CONTAINER" \
  python -m pytest -q tests/test_backbones.py tests/test_layers_losses.py -k "not tiny_shard and not variants"
