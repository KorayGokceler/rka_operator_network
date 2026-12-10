#!/bin/bash
# One-time setup on a TRUBA login node: build the Apptainer image rka.sif (rka.def: rka_solve with MLFMA + rka_py) on a
# `debug` compute node and check it.  TRUBA forbids conda / pip under /arf and heavy work on the login nodes, so nothing
# is installed on the login node and everything ends up in ONE file, $CONTAINER (default ~/containers/rka.sif).
#   bash cluster/truba/setup_env.sh                 # build if missing, then check   (~10-20 min, needs internet: apt + pip)
#   FORCE=1 bash cluster/truba/setup_env.sh         # rebuild (after C++ changes in core/ or apps/)
#   ACCOUNT=<hesap> BUILD_TIME=1:30:00 bash cluster/truba/setup_env.sh
# Alternative without internet on the compute nodes: build the same file on any Linux machine with Apptainer
#   apptainer build --fakeroot rka.sif cluster/truba/rka.def          (from the repo root)
# and copy it to $CONTAINER (rsync -avP over the VPN); then run this script again for the check only.
# The build runs under srun: keep the terminal open (tmux / screen).
set -euo pipefail
TRUBA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRUBA_DIR
source "$TRUBA_DIR/config.sh"
FORCE=${FORCE:-0}
BUILD_TIME=${BUILD_TIME:-1:30:00}        # debug queue: 4 h at most
BUILD_CPUS=${BUILD_CPUS:-8}
mkdir -p "$(dirname "$CONTAINER")"
SUM_FILE=$CONTAINER.source.sha256
src_sum() { (cd "$REPO_DIR" && find CMakeLists.txt core apps -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name 'CMakeLists.txt' \) | sort | xargs sha256sum | sha256sum | cut -d' ' -f1); }

build() {
  # Apptainer's cache and temp files go to scratch / the node's NVMe /tmp (the default ~/.apptainer hits the inode quota)
  local cache=${APPTAINER_CACHEDIR:-/arf/scratch/$USER/apptainer_cache}
  mkdir -p "$cache" "$JOB_CWD"
  echo "building $CONTAINER on a debug node (this compiles rka_solve inside the image) ..."
  srun $(sbatch_common debug) -N 1 -n 1 -c "$BUILD_CPUS" --time="$BUILD_TIME" --job-name=rka_build \
    env APPTAINER_CACHEDIR="$cache" APPTAINER_TMPDIR="/tmp/$USER-apptainer" bash -c \
    "mkdir -p /tmp/$USER-apptainer && cd '$REPO_DIR' && '$APPTAINER' build --fakeroot --force '$CONTAINER.tmp' cluster/truba/rka.def"
  mv "$CONTAINER.tmp" "$CONTAINER"
  src_sum > "$SUM_FILE"
}

if [ "$FORCE" = 1 ] || [ ! -f "$CONTAINER" ]; then build
elif [ -f "$SUM_FILE" ] && [ "$(cat "$SUM_FILE")" != "$(src_sum)" ]; then
  echo "WARNING: the C++ sources changed since $CONTAINER was built: FORCE=1 bash cluster/truba/setup_env.sh to rebuild"
else echo "image exists: $CONTAINER (FORCE=1 rebuilds)"; fi

# check on a debug node as well: solver version, a tiny MoM and a tiny MLFMA solve (the %test of the .def, again, from outside)
srun $(sbatch_common debug) -N 1 -n 1 -c 2 --time=0:15:00 --job-name=rka_check bash -c "
  set -e
  export TRUBA_DIR='$TRUBA_DIR'; source \"\$TRUBA_DIR/config.sh\"; container_prefix
  \"\${CX[@]}\" rka_solve --version
  \"\${CX[@]}\" python3 -c \"import rka_py, h5py, scipy, gmsh; print('python stack OK, gmsh', gmsh.__version__)\"
  \"\${CX[@]}\" python3 -m rka_py.datagen budget --profile $PROFILE
"
echo "Environment OK: $CONTAINER"
