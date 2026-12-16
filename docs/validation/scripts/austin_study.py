"""Austin PRIME (closed duct) convergence study: mesh density x solver accuracy at 2.58 / 5.12 GHz.

    PYTHONPATH=<repo>/python python study.py <out_dir> <ref_dir> <cache_dir> [run names...]
Each run: base PRIME mesh at a target (max) edge, rka_solve, Austin error vs reference + measurement (VV/HH).
Results are appended to <out_dir>/study.json (one record per run; finished runs are skipped).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from rka_py.datagen.baseline import austin_error, load_austin
from rka_py.datagen.basemesh import build_base_mesh
from rka_py.datagen.profiles import get_profile
from rka_py.geometry import write_obj
from rka_py.io.results import ResultFile, sigma_to_dbsm

OUT, REF, CACHE = map(Path, sys.argv[1:4])
ONLY = set(sys.argv[4:])
SOLVER = os.environ["RKA_SOLVER_PATH"]
THREADS = int(os.environ.get("STUDY_THREADS", "4"))

LU = dict(method="mom", solver={"type": "direct"})
PROD = dict(method="mlfma", solver={"type": "gmres", "restart": 50, "tol": 1e-3, "max_iter": 400, "preconditioner": "auto"},
            mlfma={"digits": 3, "leaf_box_wavelengths": 0.25, "near_field_precision": "single"})
TIGHT = dict(method="mlfma", solver={"type": "gmres", "restart": 100, "tol": 1e-5, "max_iter": 3000, "preconditioner": "auto"},
             mlfma={"digits": 5, "leaf_box_wavelengths": 0.25, "near_field_precision": "double"})

RUNS = [  # name, f_GHz, target edge mm, solver
    ("f258_e11.6_lu", 2.58, 11.6199, LU),
    ("f258_e7.75_lu", 2.58, 7.75, LU),
    ("f258_e5.86_lu", 2.58, 5.86, LU),
    ("f512_e5.86_lu", 5.12, 5.86, LU),
    ("f512_e5.86_prod", 5.12, 5.86, PROD),
    ("f512_e5.86_tight", 5.12, 5.86, TIGHT),
    ("f258_e3.9_prod", 2.58, 3.9, PROD),
    ("f512_e3.9_prod", 5.12, 3.9, PROD),
    ("f258_e2.93_prod", 2.58, 2.93, PROD),
    ("f512_e2.93_prod", 5.12, 2.93, PROD),
    ("f258_e3.9_tight", 2.58, 3.9, TIGHT),
    ("f512_e3.9_tight", 5.12, 3.9, TIGHT),
    ("f258_e2.93_tight", 2.58, 2.93, TIGHT),
    ("f512_e2.93_tight", 5.12, 2.93, TIGHT),
]

OUT.mkdir(parents=True, exist_ok=True)
db_path = OUT / "study.json"
db = json.loads(db_path.read_text()) if db_path.exists() else {}

for name, fg, edge_mm, sol in RUNS:
    if (ONLY and name not in ONLY) or name in db:
        continue
    f = fg * 1e9
    rd = OUT / name
    rd.mkdir(exist_ok=True)
    prof = get_profile("pilot", frequencies_hz=[f], mesh_edge_m=edge_mm * 1e-3)
    bm = build_base_mesh(prof, CACHE, log=lambda s: None)
    v, t = bm.vertices, bm.triangles
    e = np.concatenate([np.linalg.norm(v[t[:, i]] - v[t[:, (i + 1) % 3]], axis=1) for i in range(3)])
    lam = 299792458.0 / f
    mesh = rd / "prime.obj"
    write_obj(str(mesh), v, t)
    job = {"mesh": {"file": str(mesh.resolve()), "scale": 1.0}, "frequency_hz": f, "formulation": {"type": "CFIE", "alpha": 0.5},
           "method": sol["method"], "solver": sol["solver"],
           "excitation": {"mode": "monostatic", "theta_deg": 90.0, "phi_deg": {"start": 0.0, "stop": 180.0, "step": 1.0},
                          "polarizations": ["theta", "phi"]},
           "outputs": {"save_currents": "none"}}
    if "mlfma" in sol:
        job["mlfma"] = sol["mlfma"]
    (rd / "job.json").write_text(json.dumps(job, indent=1))
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {name}: N={len(t) * 3 // 2} ...", flush=True)
    with open(rd / "solver.jsonl", "w") as log:
        subprocess.run([SOLVER, "--config", str(rd / "job.json"), "--output", str(rd / "result.h5"), "--threads", str(THREADS)], stdout=log, stderr=subprocess.STDOUT, check=True)
    wall = time.time() - t0
    with ResultFile(rd / "result.h5") as rf:
        phi = np.asarray(rf.phi_deg)
        sig = rf.sigma_m2()
    s = {"V": sigma_to_dbsm(sig[:, 0, 0]), "H": sigma_to_dbsm(sig[:, 1, 1])}
    np.savez(rd / "sigma_db.npz", phi=phi, V=s["V"], H=s["H"])
    its = [json.loads(l).get("iterations") for l in open(rd / "solver.jsonl") if '"excitation_done"' in l]
    its = [i for i in its if i is not None]
    rec = {"f_ghz": fg, "edge_target_mm": edge_mm, "edge_target_lambda": lam / (edge_mm * 1e-3), "n_tri": int(len(t)),
           "N": int(len(t) * 3 // 2), "mean_edge_mm": float(e.mean() * 1e3), "max_edge_mm": float(e.max() * 1e3),
           "mean_edge_per_lambda": float(lam / e.mean()), "method": sol["method"], "solver": sol["solver"],
           "mlfma": sol.get("mlfma"), "wall_s": wall, "iters_mean": float(np.mean(its)) if its else None, "errors_db": {}}
    for pol in ("V", "H"):
        for kind, lab in (("ref_rcs", "ref"), ("meas.m1_rcs", "meas")):
            got = load_austin(REF, kind, pol, f)
            if got:
                rec["errors_db"][f"{pol}_{lab}"] = austin_error(phi, s[pol], got[0], got[1])
    db[name] = rec
    db_path.write_text(json.dumps(db, indent=1))
    print(f"   done {wall:.0f} s  errors {json.dumps({k: round(x, 2) for k, x in rec['errors_db'].items()})}", flush=True)
