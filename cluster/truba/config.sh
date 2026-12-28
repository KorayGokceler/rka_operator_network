# TRUBA data-generation settings - sourced by every script in cluster/truba/.
# Edit this file (or export the variables before calling a script) - nothing else needs changing.
USER=${USER:-$(id -un)}
# Modelled on the owner's rf_cavity_neural_operator/cluster/truba/config.sh (same rules, see docs/DATA_GENERATION.md §TRUBA).

# ── paths ──────────────────────────────────────────────────────────────────
if [ -z "${REPO_DIR:-}" ] && [ -n "${TRUBA_DIR:-}" ] && [ -f "$TRUBA_DIR/../../CMakeLists.txt" ]; then
  REPO_DIR=$(cd "$TRUBA_DIR/../.." && pwd)
fi
REPO_DIR=${REPO_DIR:-$HOME/rka_operator_network}
# big files live on scratch (NOT $HOME) - but scratch files are DELETED after 30 days: run collect.sh regularly
DATA_ROOT=${DATA_ROOT:-/arf/scratch/$USER/rka_surrogate}
# TRUBA rejects jobs whose working directory is not under /arf/scratch ("Lutfen islerinizi /arf/scratch/ dizini
# altinda calistiriniz"): every srun / sbatch gets --chdir here, from whichever directory the command runs
JOB_CWD=${JOB_CWD:-/arf/scratch/$USER/rka_run}
# one .sif in $HOME (scratch would purge it); built by setup_env.sh from cluster/truba/rka.def
CONTAINER=${CONTAINER:-$HOME/containers/rka.sif}
APPTAINER=${APPTAINER:-apptainer}
EXTRA_BIND=${EXTRA_BIND:-}             # more comma-separated host paths to mount in the container
BACKUP_DIR=${BACKUP_DIR:-$HOME/rka_surrogate_backup}   # collect.sh target (home: 2 TB quota, no purge)

# ── which dataset ───────────────────────────────────────────────────────────
PROFILE=${PROFILE:-large}              # pilot (18k MoM) | large / large2 (9 freq, MLFMA) | ship1 (frigate, N~133k) | uav1 (UAV, N~400k, own mesh per design) | uav2 (wide ranges, N~1M) - datagen/profiles.py
MANIFEST_SRC=${MANIFEST_SRC:-$REPO_DIR/cluster/truba/manifests/${PROFILE}_v1.json}   # committed manifest (plan output)
TEST_PILOT=${TEST_PILOT:-0}            # 1: "pilot of the large profile": 3 designs x 1 frequency x all excitations
if [ -z "${TAG:-}" ]; then             # one TAG = one consistent dataset; change it when the manifest / profile changes
  TAG=${PROFILE}_v1
  [ "$TEST_PILOT" = 1 ] && TAG=${TAG}_pilot
fi

# ── SLURM (check the current limits: `sinfo`, `lssrv`; TRUBA docs "Kuyruk Bilgisi") ──
# EXCLUDE_NODES=barbun73,barbun12: never place jobs there (a broken node fails every job within seconds).
# Concurrent-core limit (CORE_LIMIT): read from SLURM (association GrpTRES cpu=, else the QOS MaxTRESPerUser cpu=),
# 224 (4 x 56, half orfoz nodes) if neither says; set CORE_LIMIT=... to override.  MAX_PARALLEL defaults to
# CORE_LIMIT / CPUS.  barbun: 40 cores / 384 GB per node, jobs of >= 20 cores, 8.5 GB per core.  orfoz: 112-core
# nodes, jobs of >= 56 cores.  hamsi: 56 cores per node per job (TRUBA refuses other sizes).
#
# `submit_datagen.sh run` uses a POOL over the CPU partitions GEN_PARTITIONS (partition:cores per worker): one worker
# array per partition; whichever partition has room starts workers, each worker claims the next unclaimed task
# (shards/claims/), so the tasks go wherever cores are free and nothing runs twice.  Setting PARTITION=... (or
# GEN_PARTITIONS=) gives the old single-partition array job.
case "$PROFILE" in
  pilot) _P=barbun; _C=20; _MEM=16G; _T=0-06:00:00; _DPT=4 ;;   # dense MoM N~18k: ~5 GB / task
  ship1) _P=barbun; _C=20; _MEM=48G; _T=1-00:00:00; _DPT=2 ;;   # generic frigate, MLFMA N~133k: 2 designs / task
  uav1)  _P=orfoz; _C=56; _MEM=""; _T=0-12:00:00; _DPT=1; QUEUE=${QUEUE:-1} ;;   # UAV N~400k: design queue, see below
  uav2)  _P=orfoz; _C=56; _MEM=""; _T=0-04:00:00; _DPT=1; QUEUE=${QUEUE:-1}   # wide-range UAV N~1M: fewer, larger processes;
         PROC_THREADS=${PROC_THREADS:-14}; PROC_MEM_GB=${PROC_MEM_GB:-24}       # short jobs start sooner; a long
         PHIS_PER_RUN=${PHIS_PER_RUN:-50} ;;                         # sweep is solved 50 angles at a time (~30 min) and goes on in the next job
  *)     _P=barbun; _C=20; _MEM=24G; _T=1-00:00:00; _DPT=4 ;;   # MLFMA N<=155k: ~1-2 GB; 4 designs / task
esac
# QUEUE=1 (default for uav1, uav2): worker jobs on every partition of GEN_PARTITIONS; each job runs processes of ~PROC_THREADS
# cores and every process takes the next free design until none is left (queue.sbatch).  MAX_DESIGNS=n: only the first n
# designs of the manifest (raise it later and run again: the finished ones are kept).
QUEUE=${QUEUE:-0}
PROC_THREADS=${PROC_THREADS:-7}        # cores per process; `submit_datagen.sh scaling` measures the best value
PROC_MEM_GB=${PROC_MEM_GB:-10}         # memory per process (N~450k, 8 excitations at once: ~7 GB)
detect_core_limit() {   # prints the concurrent-core limit SLURM reports for $USER (empty: none found)
  command -v sacctmgr > /dev/null 2>&1 || return 0
  local v q
  v=$(timeout 15 sacctmgr -nP show assoc user="$USER" format=GrpTRES 2> /dev/null | grep -o 'cpu=[0-9]*' | head -1)
  if [ -z "$v" ]; then
    q=$(timeout 15 sacctmgr -nP show assoc user="$USER" format=QOS 2> /dev/null | head -1 | cut -d, -f1)
    [ -n "$q" ] && v=$(timeout 15 sacctmgr -nP show qos "$q" format=MaxTRESPU 2> /dev/null | grep -o 'cpu=[0-9]*' | head -1)
  fi
  echo "${v#cpu=}"
}
_USER_PARTITION=${PARTITION:-}
PARTITION=${PARTITION:-$_P}            # single-partition jobs (pilot, select, PARTITION=... runs, dataset jobs)
GEN_PARTITIONS=${GEN_PARTITIONS-orfoz:56,hamsi:56,barbun:20}   # pool of `run` (see above); empty: single partition
CPUS=${CPUS:-$_C}                      # cores per task = OpenMP threads of rka_solve (OMP_NUM_THREADS = CPUS)
if [ -n "${CORE_LIMIT:-}" ]; then CORE_LIMIT_SRC=${CORE_LIMIT_SRC:-set by hand}
elif [ -z "${SLURM_JOB_ID:-}" ]; then
  CORE_LIMIT=$(detect_core_limit); CORE_LIMIT_SRC="sacctmgr"
fi
if [ -z "${CORE_LIMIT:-}" ]; then CORE_LIMIT=224; CORE_LIMIT_SRC="default: SLURM reports none"; fi
export CORE_LIMIT CORE_LIMIT_SRC                     # jobs inherit it (--export=ALL) instead of asking sacctmgr again
MAX_PARALLEL=${MAX_PARALLEL:-$(( CORE_LIMIT / CPUS > 0 ? CORE_LIMIT / CPUS : 1 ))}   # array tasks at the same time
MEM=${MEM:-$_MEM}                      # --mem per task (large needs more than pilot per design; see docs budget table)
TIME=${TIME:-$_T}                      # wall time per task; the job is resumable at frequency level (re-submit)
DESIGNS_PER_TASK=${DESIGNS_PER_TASK:-$_DPT}
PROCS_PER_TASK=${PROCS_PER_TASK:-1}    # >1: several datagen processes per task, THREADS = CPUS / PROCS (better when the
                                       # thread scaling of MLFMA is poor beyond ~10 threads; measure in the pilot)
TIME_MARGIN_MIN=${TIME_MARGIN_MIN:-20}  # the run stops starting solver runs this long before the wall time ends
ACCOUNT=${ACCOUNT:-}                   # -A <account> if your project needs one (empty: none)
if [ -z "${SLURM_JOB_ID:-}" ] && [ $(( MAX_PARALLEL * CPUS )) -gt "$CORE_LIMIT" ]; then
  echo "config.sh: MAX_PARALLEL x CPUS = $(( MAX_PARALLEL * CPUS )) exceeds the concurrent core limit $CORE_LIMIT (AssocGrpCpuLimit; CORE_LIMIT=... to override)" >&2
  return 2 2>/dev/null || exit 2
fi

# ── derived ──────────────────────────────────────────────────────────────────
OUT_DIR=$DATA_ROOT/$TAG
SHARD_DIR=$OUT_DIR/shards
WORK_ROOT=$OUT_DIR/work
LOG_DIR=$OUT_DIR/logs
CACHE_DIR=${CACHE_DIR:-$DATA_ROOT/cache}   # base mesh / IGES cache (shared by tags)
MANIFEST=$OUT_DIR/manifest.json
MESH_DIR=${MESH_DIR:-$DATA_ROOT/meshes/$TAG}   # uav2: ready meshes <design id>.npz (missing ones are made by the run itself)
TRUBA_DIR=${TRUBA_DIR:-$REPO_DIR/cluster/truba}
SBATCH_CMD=${SBATCH_CMD:-sbatch}       # dry_sbatch.sh swaps in a printer (DRY_RUN=1)

# container_prefix: fills the array CX with the command that runs a program inside the image.
# The repo, the data root and the cache are bound explicitly (scratch is not mounted by default); PYTHONPATH puts the
# bound repo's python/ in front of the image's copy so datagen code changes need no image rebuild.
container_prefix() {
  local bind=$REPO_DIR,$DATA_ROOT,$CACHE_DIR
  if [ -n "$EXTRA_BIND" ]; then bind+=,$EXTRA_BIND; fi
  # apptainer refuses to bind a host path that does not exist (first TRUBA setup of the cavity project)
  if [ "${DRY_RUN:-0}" != 1 ]; then mkdir -p "$DATA_ROOT" "$CACHE_DIR"; fi
  CX=("$APPTAINER" exec --env "PYTHONPATH=$REPO_DIR/python" --env "MPLCONFIGDIR=/tmp/mplconfig-$USER" --env "RKA_MESH_DIR=$MESH_DIR" \
      --env "RKA_PHIS_PER_RUN=${PHIS_PER_RUN:-0}" \
      --bind "$bind" --pwd "$REPO_DIR" "$CONTAINER")
}

sbatch_common() {   # common sbatch / srun flags: partition, account, scratch working directory, excluded nodes
  [ "${DRY_RUN:-0}" = 1 ] || mkdir -p "$JOB_CWD"
  echo "-p $1 ${ACCOUNT:+-A $ACCOUNT} --chdir=$JOB_CWD${EXCLUDE_NODES:+ --exclude=$EXCLUDE_NODES}"
}

n_designs() {   # number of designs in the manifest (the pilot-of-large uses the first PILOT_DESIGNS only)
  local n
  n=$(grep -c '"id": "d' "$1" 2> /dev/null || echo 0)
  if [ "$TEST_PILOT" = 1 ]; then n=${PILOT_DESIGNS:-3}; fi
  echo "$n"
}

# ── surrogate training (GPU) - submit_sweep.sh / sweep.sbatch / setup_train_env.sh ──────────────────────────────
# Partition names and per-GPU core rules change: check `sinfo -o "%P %G %c %m %l" | grep -i cuda` before the first run.
TRAIN_CONTAINER=${TRAIN_CONTAINER:-$HOME/containers/rka_train.sif}
GPU_PARTITION=${GPU_PARTITION:-palamut-cuda}
GPU_CPUS=${GPU_CPUS:-16}               # cores per GPU job (TRUBA ties a minimum core count to each GPU)
GPU_MEM=${GPU_MEM:-64G}
GPU_TIME=${GPU_TIME:-1-00:00:00}       # sweeps resume from last.ckpt: resubmitting continues where a task stopped
GPU_PARALLEL=${GPU_PARALLEL:-4}        # array tasks (GPUs) at the same time
