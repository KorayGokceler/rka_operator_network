"""UAV family of the data generator: every design has its own mesh; shared design queue."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh")
from rka_py.datagen import cli  # noqa: E402
from rka_py.datagen.profiles import get_profile  # noqa: E402
from rka_py.datagen.queue import DesignQueue  # noqa: E402
from rka_py.datagen.run_design import DesignRunner, plan_solver_runs  # noqa: E402
from rka_py.datagen.sampling import design_label_map, plan_designs, random_angles, read_manifest  # noqa: E402
from rka_py.datagen.shard import ShardSet  # noqa: E402
from rka_py.geometry.families import is_remeshed, kind_of, kind_of_params, params_of  # noqa: E402
from rka_py.geometry.uav import UAV_PARAM_NAMES, UAV_PARAMS, spec_from_params  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def test_family_and_plan():
    p = get_profile("uav1")
    assert kind_of(p.base_geometry) == "uav" and is_remeshed(p.base_geometry) and not is_remeshed("generic-frigate-v1")
    assert params_of(p.base_geometry) == UAV_PARAMS and kind_of_params(UAV_PARAM_NAMES) == "uav"
    ok = lambda x: not spec_from_params(x).problems()  # noqa: E731
    m = plan_designs(p, 20, 4, 5, 0, seed=3, n_angles=10, n_test_full=2, sweep_freqs=[2], eval_first=True, validate=ok)
    assert [d["split"] for d in m["designs"]] == ["test"] * 5 + ["val"] * 4 + ["train"] * 20
    assert [d["id"] for d in m["designs"]] == [f"d{i:06d}" for i in range(29)]
    lm = [design_label_map(d, p) for d in m["designs"]]
    assert [len(x[2]) for x in lm[:3]] == [p.n_exc, p.n_exc, 20] and len(lm[0][0]) == 20
    assert lm[10][0] != lm[10][1] != lm[11][1]                            # other angles at every frequency and design
    for d in m["designs"]:
        assert ok(dict(zip(m["param_names"], d["params"])))


def test_random_angles_are_stratified():
    rng = np.random.default_rng(0)
    for _ in range(20):
        e = np.array(random_angles(rng, 361, 2, 20))
        a = e[::2] // 2
        assert e.size == 40 and np.array_equal(e[1::2], e[::2] + 1) and np.all(np.diff(a) > 0) and a.max() <= 360
        lo = np.arange(21) * 361 // 20
        assert np.all((a >= lo[:-1]) & (a < lo[1:]))


def test_queue_claims(tmp_path):
    q = DesignQueue(tmp_path, stale_s=0.6, beat_s=0.1)
    won = []
    ths = [threading.Thread(target=lambda: won.append(DesignQueue(tmp_path, stale_s=0.6, beat_s=0.1).claim("d0"))) for _ in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    c = [x for x in won if x]
    assert len(c) == 1
    time.sleep(1.0)
    assert q.claim("d0") is None                                          # the heartbeat keeps the claim alive
    c[0]._stop.set()                                                      # the process dies without releasing
    time.sleep(1.0)
    c2 = q.claim("d0")
    assert c2 is not None
    q.partial("d0").write_text("x")
    q.commit("d0")
    c2.release()
    assert q.done("d0") and q.claim("d0") is None and not (tmp_path / "claims" / "d0").exists()


def test_committed_manifest_and_truba_commands(tmp_path):
    f = REPO / "cluster/truba/manifests/uav1_v1.json"
    m = read_manifest(f)
    p = get_profile("uav1")
    assert m["profile"] == json.loads(json.dumps(p.to_dict())) and len(m["designs"]) == 1024
    assert sum(1 for ln in f.read_text().splitlines() if '"id": "d' in ln) == 1024          # the scripts count with grep
    for k, d in enumerate(m["designs"][:64]):                          # test and val: one full sweep each, frequencies in turn
        assert d["split"] == ("test" if k < 32 else "val")
        assert [len(d["labels"][str(f)]) for f in range(3)] == [p.n_exc if f == k % 32 % 3 else 40 for f in range(3)]
    assert all(len(v) == 40 for d in m["designs"][64:] for v in d["labels"].values())
    env = {k: v for k, v in os.environ.items() if k not in ("PARTITION", "CORE_LIMIT", "GEN_PARTITIONS")}
    env.update(PROFILE="uav1", CORE_LIMIT="224", MAX_DESIGNS="256", DATA_ROOT=str(tmp_path))

    def sbatch(mode, **kw):
        r = subprocess.run(["bash", str(REPO / "cluster/truba/submit_datagen.sh"), mode, "--dry-run"], capture_output=True, text=True,
                           env=dict(env, **kw))
        assert r.returncode == 0, r.stderr
        return r.stdout, [ln for ln in r.stderr.splitlines() if ln.startswith("[dry-run] sbatch")]
    out, cmd = sbatch("run")
    assert "256 of 256 designs left" in out and len(cmd) == 3
    for c, cores, arr, mem in zip(cmd, (56, 56, 20), ("0-11%4", "0-11%4", "0-32%11"), (80, 80, 30)):
        assert f"-c {cores} " in c and f"--array={arr} " in c and f"--mem={mem}G" in c and c.endswith("queue.sbatch")
    d = tmp_path / "uav1_v1" / "shards"
    d.mkdir(parents=True)
    for i in range(250):
        (d / f"shard_d{i:06d}.h5").touch()
    out, cmd = sbatch("run")
    assert "6 of 256 designs left" in out and "--array=0-0%4" in cmd[0] and "--array=0-1%11" in cmd[2]
    out, cmd = sbatch("pilot")
    assert len(cmd) == 1 and "--array=0-0%4" in cmd[0] and "-p orfoz" in cmd[0]
    out, cmd = sbatch("scaling")
    assert len(cmd) == 1 and "scaling.sbatch" in cmd[0]


def test_queue_job_splits_every_core(tmp_path):
    """queue.sbatch with a stand-in for the container: pinned processes that use all cores of the job."""
    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 4:
        pytest.skip("needs 4 cores")
    app = tmp_path / "app"
    app.write_text('#!/bin/bash\necho "ARGS $* CPUS $(taskset -cp $$ | sed "s/.*: //") OMP $OMP_NUM_THREADS"\n')
    app.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("PARTITION", "CORE_LIMIT", "OMP_NUM_THREADS")}
    env.update(PROFILE="uav1", TRUBA_DIR=str(REPO / "cluster/truba"), DATA_ROOT=str(tmp_path), CACHE_DIR=str(tmp_path / "c"),
               APPTAINER=str(app), CORE_LIMIT="224", SLURM_JOB_ID="1", SLURM_CPUS_PER_TASK="4", PROC_THREADS="3", USER="nobody_x", CPUS="4")
    r = subprocess.run(["bash", str(REPO / "cluster/truba/queue.sbatch")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = [ln for ln in r.stdout.splitlines() if "ARGS" in ln]
    assert len(lines) == 1 and "OMP 4" in lines[0] and "--queue" in lines[0] and "--time-budget-h 11.667" in lines[0]
    r = subprocess.run(["bash", str(REPO / "cluster/truba/queue.sbatch")], capture_output=True, text=True, env=dict(env, PROC_THREADS="1"))
    cpus = sorted(re.search(r"CPUS (\S+) OMP (\d+)", ln).groups() for ln in r.stdout.splitlines() if "ARGS" in ln)
    assert len(cpus) == 4 and len({c for c, _ in cpus}) == 4 and {o for _, o in cpus} == {"1"}


def test_solver_gets_every_core_after_gmsh(tmp_path):
    """With OMP_PROC_BIND set, importing gmsh binds the Python thread to one core; the solver must not inherit that."""
    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("needs 2 cores")
    fake = tmp_path / "solver"
    fake.write_text('#!/bin/bash\ntaskset -cp $$ | sed "s/.*: //" > "$4"\necho \'{"event": "done"}\'\n')
    fake.chmod(0o755)
    code = f"""
import os, pathlib
from rka_py.datagen.run_design import DesignRunner
from rka_py.datagen.profiles import get_profile
n = len(os.sched_getaffinity(0))
import gmsh
d = pathlib.Path({str(tmp_path)!r})
r = DesignRunner(get_profile("uav1"), None, None, d, solver={str(fake)!r}, threads=n, log=lambda _: None)
print(n, len(os.sched_getaffinity(0)))
r._execute({{}}, "x", d, 30.0, False)
"""
    env = dict(os.environ, PYTHONPATH=str(REPO / "python"), OMP_PROC_BIND="close", OMP_PLACES="cores")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    want = subprocess.run("taskset -cp $$ | sed 's/.*: //'", shell=True, capture_output=True, text=True).stdout.strip()
    assert (tmp_path / "x.tmp.h5").read_text().strip() == want, out.stdout


def test_queue_job_requeue_and_cancel(tmp_path):
    """Pending workers are cancelled only when the whole queue is finished; a job that ran out of time requeues itself."""
    for name in ("scancel", "scontrol"):
        f = tmp_path / name
        f.write_text(f'#!/bin/bash\necho "{name.upper()} $*"\n')
        f.chmod(0o755)
    app = tmp_path / "app"
    app.write_text("#!/bin/bash\nexit $FAKE_RC\n")
    app.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("PARTITION", "CORE_LIMIT", "OMP_NUM_THREADS", "TIME")}
    env.update(PROFILE="uav2", TRUBA_DIR=str(REPO / "cluster/truba"), DATA_ROOT=str(tmp_path), CACHE_DIR=str(tmp_path / "c"), APPTAINER=str(app),
               CORE_LIMIT="224", SLURM_JOB_ID="7", SLURM_CPUS_PER_TASK="4", PROC_THREADS="4", USER="nobody_x", CPUS="4", PATH=f"{tmp_path}:{os.environ['PATH']}")

    def run(rc, **k):
        x = subprocess.run(["bash", str(REPO / "cluster/truba/queue.sbatch")], capture_output=True, text=True, env=dict(env, FAKE_RC=str(rc), **k))
        return x.returncode, "SCANCEL" in x.stdout, "SCONTROL requeue 7" in x.stdout

    assert run(0) == (0, True, False)
    assert run(76) == (0, False, False)                      # designs still run in other jobs
    assert run(75) == (0, False, True)
    assert run(75, SLURM_RESTART_COUNT="8") == (0, False, False)
    assert run(1) == (1, False, False)


def test_long_sweeps_are_cut_and_resumed(tmp_path):
    es = [2 * i + j for i in range(7) for j in (0, 1)]
    runs = plan_solver_runs(es, 2, "mlfma", 3)
    assert [len(r.phi_idx) for r in runs] == [3, 3, 1] and sorted(e for r in runs for e in r.global_excitations(2)) == es
    assert len(plan_solver_runs(es, 2, "mlfma")) == 1
    solver = os.environ.get("RKA_SOLVER_PATH")
    if not solver or not Path(solver).is_file():
        pytest.skip("RKA_SOLVER_PATH not set")
    p = get_profile("uav1", frequencies_hz=[1.2e9], mesh_edge_m=0.02, phi_step=30.0, threads=4)
    run = DesignRunner(p, None, None, tmp_path, solver=solver, log=lambda _: None)
    os.environ["RKA_PHIS_PER_RUN"] = "2"
    try:
        assert run.run_design("d1", {}, "test", {0: [0, 1, 2, 3]}).runs_done == 1
        r = run.run_design("d1", {}, "test", {0: list(range(2 * p.n_phi))})
    finally:
        del os.environ["RKA_PHIS_PER_RUN"]
    assert r.status == "ok" and r.runs_skipped == 1 and r.runs_done == -(-p.n_phi // 2) - 1 and r.record.mask.all()
    one = run.run_design("d2", {}, "test", {0: list(range(2 * p.n_phi))})
    assert one.runs_done == 1
    a, b = r.record.sigma, one.record.sigma
    big = b > 1e-3 * b.max()
    assert np.abs(10 * np.log10(a[big] / b[big])).max() < 0.1


def test_end_to_end_two_processes(tmp_path):
    """Two processes share a queue; every design has its own number of unknowns; the pack keeps the topologies."""
    solver = os.environ.get("RKA_SOLVER_PATH")
    if not solver or not Path(solver).is_file():
        pytest.skip("RKA_SOLVER_PATH not set")
    ver = subprocess.run([solver, "--version"], capture_output=True, text=True).stdout
    if "0.1." in ver:
        pytest.skip("rka_solve without solver.block_size")
    p = get_profile("uav1", frequencies_hz=[1.6e9, 1.9e9], mesh_edge_m=0.016, phi_step=5.0, threads=2)
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps(p.to_dict()))
    man = tmp_path / "m.json"
    assert cli.main(["plan", "--profile", str(pj), "--out", str(man), "--n-train", "3", "--n-val", "0", "--n-test", "1", "--n-ood", "0",
                     "--angles", "3", "--n-test-full", "0", "--eval-first"]) == 0
    q = tmp_path / "shards"
    cmd = [sys.executable, "-m", "rka_py.datagen", "run", "--manifest", str(man), "--queue", str(q), "--threads", "2"]
    env = dict(os.environ, PYTHONPATH=str(REPO / "python"), RKA_PHIS_PER_RUN="2")                      # 3 angles: runs of 2 + 1
    ps = [subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    logs = [x.communicate()[1] for x in ps]
    assert all(x.returncode in (0, 76) for x in ps) and any(x.returncode == 0 for x in ps), logs     # 76: the other one was still solving
    assert sum(len(re.findall(r"d\d+: ok in", x)) for x in logs) == 4 and all(": ok in" in x for x in logs), logs
    files = sorted(q.glob("shard_*.h5"))
    assert len(files) == 4 and not list((q / "claims").glob("d*")) and not list((tmp_path / "work").glob("d*"))
    pack = tmp_path / "pack.h5"
    assert cli.main(["pack", "--out", str(pack), *map(str, files)]) == 0
    lab = {d["id"]: design_label_map(d, p) for d in read_manifest(man)["designs"]}
    with ShardSet([pack]) as a:
        ns = set()
        for did in a.design_ids():
            md = a.read_design(did, with_coeff=True)
            ns.add(md.n_unknowns)
            assert md.status == "ok" and md.rwg["edge_v0"].size == md.n_unknowns == md.coeff.shape[2]
            assert md.triangles.max() < md.vertices.shape[0] and md.triangles.shape[0] * 3 == 2 * md.n_unknowns     # closed
            assert np.nanmax(md.max_rel_residual) <= 1.05e-3
            for f, es in lab[did].items():
                assert set(np.nonzero(md.mask[f])[0]) == set(es)
                have = np.isfinite(md.coeff[f]).all(1)
                assert set(md.coeff_exc_index[have]) == set(es)                                     # every solved current
        assert len(ns) >= 3
    small = tmp_path / "small.h5"
    assert cli.main(["subset", "--out", str(small), "--coef", "count:9", "--coef-dtype", "f16", str(pack)]) == 0
    assert small.stat().st_size < pack.stat().st_size
    with ShardSet([pack]) as a, ShardSet([small]) as b:
        for did in a.design_ids():
            x, y = a.read_design(did, with_coeff=True), b.read_design(did, with_coeff=True)
            ia = np.searchsorted(x.coeff_exc_index, y.coeff_exc_index)
            u, w = x.coeff[:, ia], y.coeff
            n_all, n_kept = np.isfinite(x.coeff).all(2).sum(1), np.isfinite(w).all(2).sum(1)
            assert np.all(n_kept >= np.minimum(n_all, 9))                 # count:9 holds at every frequency
            ok = np.isfinite(u).all(2)
            assert np.array_equal(ok, np.isfinite(w).all(2)) and ok.any()
            assert np.linalg.norm(u[ok] - w[ok]) < 1e-3 * np.linalg.norm(u[ok]) and np.array_equal(x.sigma, y.sigma, equal_nan=True)


def test_uav2_ready_meshes(tmp_path, monkeypatch):
    """The wide family: larger model, meshes made beforehand, bad designs replaced, `run` picks the ready mesh up."""
    from rka_py.datagen.meshes import key_of
    from rka_py.datagen.run_design import ready_mesh
    from rka_py.geometry.uav import UAV_WIDE_PARAMS

    p = get_profile("uav2", mesh_edge_m=0.024, frequencies_hz=[1.2e9], phi_step=5.0)
    assert params_of(p.base_geometry) == UAV_WIDE_PARAMS and is_remeshed(p.base_geometry)
    assert all(w.lo <= n.lo and w.hi >= n.hi and w.name == n.name and w.unit == n.unit for w, n in zip(UAV_WIDE_PARAMS, UAV_PARAMS))
    pj, out, man = tmp_path / "p.json", tmp_path / "meshes", tmp_path / "m.json"
    pj.write_text(json.dumps(p.to_dict()))
    cmd = ["meshes", "--profile", str(pj), "--n-train", "2", "--n-val", "0", "--n-test", "1", "--n-ood", "0", "--angles", "3", "--n-test-full", "1",
           "--eval-first", "--out", str(out), "--manifest", str(man), "--jobs", "2"]
    (out / "by_params").mkdir(parents=True)
    assert cli.main(["plan", *cmd[1:-6], "--out", str(man)]) == 0
    first = read_manifest(man)["designs"]
    (out / "rejected.json").write_text(json.dumps({key_of(first[1]["params"]): "test"}))
    assert cli.main(cmd) == 0
    m = read_manifest(man)
    assert len(m["designs"]) == 3 and first[1]["params"] not in [d["params"] for d in m["designs"]]
    assert [len(d["labels"]["0"]) for d in m["designs"]] == [74, 6, 6]
    monkeypatch.setenv("RKA_MESH_DIR", str(out))
    for d in m["designs"]:
        v, t, rep = ready_mesh(d["id"], np.array(d["params"]))
        assert rep["valid"] and rep["n_unknowns"] == 3 * len(t) // 2
        assert 1.5 * d["params"][0] * 0.95 < np.ptp(v[:, 1]) < 1.5 * (d["params"][0] + 0.6)
    assert ready_mesh(m["designs"][0]["id"], np.array(m["designs"][1]["params"])) is None
    again = tmp_path / "again"                                             # the same meshes from the finished manifest
    assert cli.main(["meshes", "--from-manifest", str(man), "--out", str(again), "--jobs", "2"]) == 0
    for d in m["designs"]:
        a, b = np.load(out / f"{d['id']}.npz"), np.load(again / f"{d['id']}.npz")
        assert np.array_equal(a["t"], b["t"]) and np.array_equal(a["v"], b["v"])


def test_uav_design_checks():
    s = lambda **k: spec_from_params(k).problems()  # noqa: E731
    assert not s() and s(wing_z=0.08, fuse_height=0.12) and s(te_sweep_deg=20, prop_d=0.28) and s(camera_d=0.045, camera_x=0.2, nose_fullness=0.6)
