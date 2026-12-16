#!/bin/bash
# One dataset file: python -m rka_py.datagen $DS_MODE --out $DS_OUT $DS_INPUTS $DS_ARGS (submitted by
# submit_dataset.sh).  Datagen image (h5py + numpy, no torch); single process, I/O bound.  Writes $DS_OUT.tmp and
# renames it at the end, so a killed job leaves no half file under the final name.
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
source "${TRUBA_DIR:?}/config.sh"
EXTRA_BIND=$(dirname "$DS_OUT")${EXTRA_BIND:+,$EXTRA_BIND}
container_prefix
echo "[dataset] $(date -Is) host=$(hostname) $DS_MODE -> $DS_OUT"
eval "args=($DS_ARGS)"
# shellcheck disable=SC2086,SC2154
"${CX[@]}" python3 -m rka_py.datagen "$DS_MODE" --out "$DS_OUT" $DS_INPUTS "${args[@]}"
ls -l "$DS_OUT"
echo "[dataset] $(date -Is) done"
