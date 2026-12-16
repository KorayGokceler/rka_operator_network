#!/bin/bash
# Pack shards into ONE dataset file with precomputed features (rka_surrogate.tools.pack_dataset). Submitted by
# submit_pack.sh; CPU only (the training image: PyTorch + h5py). Writes $PACK_OUT.tmp and renames it at the end.
#SBATCH -J rka_pack
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
source "${TRUBA_DIR:?}/config.sh"
echo "[pack] $(date -Is) host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} -> $PACK_OUT (tokens $PACK_TOKENS)"
export OMP_NUM_THREADS=1
bind=$REPO_DIR,$DATA_ROOT
if [ -n "${EXTRA_BIND:-}" ]; then bind+=,$EXTRA_BIND; fi
# shellcheck disable=SC2086
"$APPTAINER" exec --env "PYTHONPATH=$REPO_DIR/surrogate:$REPO_DIR/python" --bind "$bind" --pwd "$REPO_DIR" \
  "$TRAIN_CONTAINER" \
  python -m rka_surrogate.tools.pack_dataset --out "$PACK_OUT" --tokens "$PACK_TOKENS" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" $SHARDS
ls -l "$PACK_OUT"
