#!/bin/bash
# Copy the finished shards from scratch to a safe place (scratch files are DELETED after 30 days, no backup!).
#   bash cluster/truba/collect.sh                 # rsync shards + manifest + logs -> $BACKUP_DIR/$TAG/ (default ~/rka_surrogate_backup)
#   bash cluster/truba/collect.sh export          # ALSO write the slim Drive/Colab copy (python -m rka_py.datagen export)
#   MAX_GB=15 COEFF_FREQS=0,4,8 COEFF_EVERY=3 bash cluster/truba/collect.sh export
# Afterwards copy $BACKUP_DIR/$TAG/drive_shards to Google Drive (from your own computer: rsync -avP / rclone).
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
echo "!! REMINDER: $DATA_ROOT is scratch: files older than 30 days are deleted automatically (no backup)."
DEST=$BACKUP_DIR/$TAG
mkdir -p "$DEST/shards" "$DEST/logs"
rsync -avP --partial --include='shard_*.h5' --include='task_*.done' --exclude='*' "$SHARD_DIR/" "$DEST/shards/"
cp -u "$MANIFEST" "$DEST/" 2> /dev/null || true
rsync -a "$LOG_DIR/" "$DEST/logs/" 2> /dev/null || true
du -sh "$DEST"
if [ "${1:-}" = export ]; then
  container_prefix
  ARGS=(--max-gb "${MAX_GB:-15}")
  [ -n "${COEFF_FREQS:-}" ] && ARGS+=(--coeff-freqs "$COEFF_FREQS")
  [ -n "${COEFF_EVERY:-}" ] && ARGS+=(--coeff-every "$COEFF_EVERY")
  # export reads the backup copy (the home quota is 2 TB; the slim copy is a fraction of it)
  "${CX[@]}" python3 -m rka_py.datagen export "${ARGS[@]}" --out "$DEST/drive_shards" "$DEST"/shards/shard_*.h5
  du -sh "$DEST/drive_shards"
fi
echo "Done. Shards in $DEST/shards. Re-run after every batch of finished tasks."
