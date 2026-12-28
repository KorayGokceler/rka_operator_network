#!/bin/bash
# How many cores per process?  The same UAV solve (one frequency, 8 excitations) with the whole job filled by processes of
# 4, 7, 14 and 28 cores, one configuration after the other (~15 min):   bash cluster/truba/submit_datagen.sh scaling
# The table gives core-seconds per process: the smallest "core-s solve" + "core-s setup" is the best PROC_THREADS.
#SBATCH -N 1
#SBATCH -n 1
set -euo pipefail
source "$TRUBA_DIR/config.sh"
command -v module > /dev/null && module purge || true
container_prefix
CORES=${SLURM_CPUS_PER_TASK:-$CPUS}
W=$OUT_DIR/scaling_${SLURM_JOB_ID:-x}; mkdir -p "$W"
"${CX[@]}" python3 - "$W" "$PROFILE" <<'PY'
import json, sys
from rka_py.datagen.profiles import get_profile
from rka_py.geometry import write_obj
from rka_py.geometry.uav import uav_mesher
p, w = get_profile(sys.argv[2]), sys.argv[1]
v, t = uav_mesher(p).mesh({})
write_obj(f"{w}/mesh.obj", v, t)
json.dump({"mesh": {"file": f"{w}/mesh.obj", "scale": 1.0}, "frequency_hz": 9.65e9, "method": "mlfma", "solver": p.solver, "mlfma": p.mlfma,
           "excitation": {"mode": "monostatic", "theta_deg": 85.0, "phi_deg": [10, 50, 100, 150], "polarizations": ["theta", "phi"]},
           "outputs": {"save_currents": "none", "save_coefficients": False}}, open(f"{w}/job.json", "w"))
PY
export OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1
first=$(taskset -cp $$ | sed 's/.*: //; s/[-,].*//')
printf '%8s %8s %12s %12s %12s\n' processes cores wall_s core-s_setup core-s_solve
for T in ${SCALING_THREADS:-4 7 14 28}; do
  P=$(( CORES / T )); [ "$P" -ge 1 ] || continue
  pids=()
  for ((i = 0; i < P; i++)); do
    a=$(( first + i * T ))
    OMP_NUM_THREADS=$T taskset -c "$a-$(( a + T - 1 ))" "${CX[@]}" rka_solve --config "$W/job.json" --output "$W/o_${T}_$i.h5" --threads "$T" \
      > "$W/e_${T}_$i.jsonl" 2> /dev/null &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  "${CX[@]}" python3 - "$W" "$T" "$P" <<'PY'
import glob, json, sys
w, T, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tot, sol = [], []
for f in glob.glob(f"{w}/e_{T}_*.jsonl"):
    ev = [json.loads(x) for x in open(f) if x.startswith("{")]
    tot.append(max(e["seconds"] for e in ev if e["event"] == "done"))
    sol.append(sum(e["seconds"] for e in ev if e["event"] == "excitation_done"))
m = lambda x: sum(x) / len(x)
print(f"{P:8d} {T:8d} {m(tot):12.1f} {T * (m(tot) - m(sol)):12.0f} {T * m(sol):12.0f}", flush=True)
PY
done
rm -f "$W"/o_*.h5
