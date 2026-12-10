#!/bin/bash
# Stand-in for sbatch under DRY_RUN=1: prints the command, submits nothing, returns a placeholder job id.
#   bash cluster/truba/dry_sbatch.sh            -> prints the sbatch commands submit_datagen.sh WOULD run (default profile)
#   PROFILE=pilot bash cluster/truba/dry_sbatch.sh
# Called with arguments it behaves like `sbatch` (prints "[dry-run] sbatch ..." to stderr, "DRY<n>" to stdout).
if [ $# -eq 0 ]; then
  TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  export DRY_RUN=1 SBATCH_CMD="$TRUBA_DIR/dry_sbatch.sh" USER=${USER:-user}
  exec bash "$TRUBA_DIR/submit_datagen.sh" run --dry-run
fi
N_FILE=${DRY_COUNTER:-/tmp/rka_dry_${USER:-user}}
n=$(( $(cat "$N_FILE" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$N_FILE"
out="[dry-run] sbatch"
for a in "$@"; do
  if [[ $a =~ ^[A-Za-z0-9_./:=,%@+-]+$ ]]; then out+=" $a"; else out+=" $(printf '%q' "$a")"; fi
done
echo "$out" >&2
echo "DRY$n"
