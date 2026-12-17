"""Data generation: sampling, shard writer/reader/merge/export/inspect, and a tiny end-to-end run."""
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from rka_py.datagen.profiles import PROFILES, Profile, get_profile
from rka_py.datagen.run_design import plan_solver_runs
from rka_py.datagen.sampling import design_label_map, plan_designs, read_manifest, write_manifest
from rka_py.datagen.shard import DesignRecord, ShardSet, ShardWriter, merge_shards
from rka_py.datagen.inspect import inspect_shards
from rka_py.datagen.export import export_shards
from rka_py.geometry.morph import PARAMS

REPO = Path(__file__).resolve().parents[2]


def tiny_profile(**kw) -> Profile:
    base = dict(name="tiny", frequencies_hz=[2.5e9, 3.0e9], phi_step=45.0, mesh_edge_m=0.012, threads=2,
                coeff_every=3, retries=0)
    base.update(kw)
    return get_profile("pilot", **base)


# ---------------------------------------------------------------------------------------------
# profiles / sampling
# ---------------------------------------------------------------------------------------------
def test_profiles_match_the_spec():
    p, L = PROFILES["pilot"], PROFILES["large"]
    assert p.method == "mom" and p.solver["type"] == "direct" and p.n_freq == 5 and p.n_exc == 362
    assert L.method == "mlfma" and L.solver["type"] == "gmres" and L.solver["preconditioner"] == "auto"
    assert L.n_freq == 9 and L.frequencies_hz[0] == 10e9 and L.frequencies_hz[-1] == 15e9
    assert L.n_phi == 181 and L.n_exc == 362 and L.coeff_every == 20
    assert abs(L.mesh_edge_m - 299792458.0 / 15e9 / 10) < 1e-4          # lambda/10 of the top frequency
    ce = L.coeff_excitations()
    assert 18 <= ce.size <= 19 and set(ce % 2) == {0, 1}                  # both polarizations, phi every 10 deg
    assert np.all(np.diff(ce // 2) == 10) is np.True_ or set(np.diff(ce // 2)) == {10}


def test_sampling_is_deterministic_and_well_formed():
    prof = tiny_profile()
    m1 = plan_designs(prof, 8, 2, 3, 2, seed=5)
    m2 = plan_designs(prof, 8, 2, 3, 2, seed=5)
    m3 = plan_designs(prof, 8, 2, 3, 2, seed=6)
    assert m1 == m2 and m1 != m3
    ids = [d["id"] for d in m1["designs"]]
    assert ids == sorted(set(ids)) and len(ids) == 15
    cnt = {s: sum(d["split"] == s for d in m1["designs"]) for s in ("train", "val", "test", "ood")}
    assert cnt == {"train": 8, "val": 2, "test": 3, "ood": 2}
    lo, hi = np.array(m1["param_lo"]), np.array(m1["param_hi"])
    for d in m1["designs"]:
        x = np.array(d["params"])
        inside = np.all((x >= lo) & (x <= hi))
        assert inside == (d["split"] != "ood")
        assert np.all(x >= lo - 0.15 * (hi - lo) - 1e-12) and np.all(x <= hi + 0.15 * (hi - lo) + 1e-12)
    # test designs come from a separate sequence
    pool = {tuple(d["params"]) for d in m1["designs"] if d["split"] in ("train", "val")}
    assert not pool & {tuple(d["params"]) for d in m1["designs"] if d["split"] == "test"}
    assert m1["param_names"] == [p.name for p in PARAMS]


def test_sampling_validity_filter_and_subsets(tmp_path):
    prof = tiny_profile()
    rej = lambda p: p["sweep_deg"] >= 0         # valid = positive sweep: rejects half of the box  # noqa: E731
    m = plan_designs(prof, 6, 0, 2, 0, seed=1, validate=rej, frac_exc=0.5, frac_freq=0.5)
    assert all(d["params"][0] >= 0 for d in m["designs"]) and m["n_rejected"] > 0
    tr = [d for d in m["designs"] if d["split"] == "train"]
    lm = design_label_map(tr[0], prof)
    assert len(lm) == 1 and len(next(iter(lm.values()))) == int(np.ceil(0.5 * prof.n_exc))
    te = [d for d in m["designs"] if d["split"] == "test"]
    assert all(d["labels"] is None for d in te)                     # test designs are simulated fully
    assert len(design_label_map(te[0], prof)) == prof.n_freq
    f = tmp_path / "m.json"
    write_manifest(f, m)
    assert read_manifest(f) == json.loads(f.read_text())


def test_plan_solver_runs():
    # direct solver: one run over the phi x pol hull
    runs = plan_solver_runs([0, 3, 4], 2, "mom")
    assert len(runs) == 1 and runs[0].phi_idx == [0, 1, 2] and runs[0].pol_idx == [0, 1]
    # iterative solver: exact Cartesian blocks, no wasted solves
    runs = plan_solver_runs([0, 1, 2, 5], 2, "mlfma")      # (phi0: th, ph) (phi1: th) (phi2: ph)
    got = sorted(e for r in runs for e in r.global_excitations(2))
    assert got == [0, 1, 2, 5] and len(runs) == 3
    assert plan_solver_runs([], 2, "mlfma") == []


# ---------------------------------------------------------------------------------------------
# shard writer / reader
# ---------------------------------------------------------------------------------------------
def fake_record(prof: Profile, did: str, split="train", seed=0, mask=None, rwg_shift=0, n=40, round_=0):
    rng = np.random.default_rng(seed)
    nf, na, npol = prof.n_freq, prof.n_phi, prof.n_pol
    shape = (nf, na, npol, 2)
    m = np.ones((nf, na * npol), np.uint8) if mask is None else mask
    m4 = m.reshape(nf, na, npol)[..., None].astype(bool)

    def lab(x):
        return np.where(np.broadcast_to(m4, shape), x, np.nan).astype(np.float32)
    tri = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], np.int32)
    rwg = {k: (np.arange(n, dtype=np.int32) + rwg_shift) % 7 for k in
           ("edge_v0", "edge_v1", "tri_plus", "tri_minus", "vert_plus", "vert_minus")}
    cidx = prof.coeff_excitations()
    coeff = rng.normal(size=(nf, cidx.size, n)) + 1j * rng.normal(size=(nf, cidx.size, n))
    return DesignRecord(
        did, rng.uniform(-1, 1, 5), split, "ok", round=round_, n_unknowns=n, solver_method="mom",
        mesh_quality={"valid": True}, vertices=rng.normal(size=(4, 3)), triangles=tri, rwg=rwg,
        sigma=lab(rng.uniform(size=shape)), ff_re=lab(rng.normal(size=shape)), ff_im=lab(rng.normal(size=shape)),
        mask=m, t_exc=np.where(m, 0.01, np.nan).astype(np.float32), setup_seconds=np.full(nf, 1.5, np.float32),
        solve_seconds=np.full(nf, 2.0), max_rel_residual=np.full(nf, 1e-4),
        n_iterations=np.where(m, 12, -1).astype(np.int32), coeff_exc_index=cidx,
        coeff_loader=lambda fi, e: coeff[fi, int(np.where(cidx == e)[0][0])])


def test_shard_contract_roundtrip(tmp_path):
    prof = tiny_profile()
    path = tmp_path / "s.h5"
    r1, r2 = fake_record(prof, "d000000", seed=1), fake_record(prof, "d000001", "val", seed=2)
    r3 = fake_record(prof, "d000002", "test", seed=3, rwg_shift=1)             # different RWG ordering -> own topology
    with ShardWriter(path, prof) as w:
        assert w.write_design(r1) == "shared"
        assert w.write_design(r2) == "shared"
        assert w.write_design(r3) == "own"
        w.write_design(DesignRecord("d000003", np.zeros(5), "train", "failed", "boom"))
        with pytest.raises(ValueError):
            w.write_design(r1)                                                    # append-only
    with h5py.File(path, "r") as f:
        a = f.attrs
        assert a["format"] == "rka-surrogate" and int(a["format_version"]) == 1
        assert [x.decode() for x in a["param_names"]] == [p.name for p in PARAMS]
        assert a["param_lo"].shape == (5,) and a["frequencies_hz"].shape == (2,) and a["phi_deg"].shape == (5,)
        assert [x.decode() for x in a["polarizations"]] == ["theta", "phi"]
        for key in ("family", "base_geometry", "generator_version", "created_at"):
            assert key in a
        assert f["topology/triangles"].dtype == np.int32 and f["topology/rwg/edge_v0"].shape == (40,)
        g = f["designs/d000000"]
        assert g["sigma_m2"].shape == (2, 5, 2, 2) and g["sigma_m2"].dtype == np.float32
        assert g["far_field_re"].shape == g["far_field_im"].shape == (2, 5, 2, 2)
        assert g["label_mask"].shape == (2, 10) and g["label_mask"].dtype == np.uint8
        assert g["solve_seconds_per_exc"].shape == (2, 10) and g["setup_seconds"].shape == (2,)
        nc = g["coeff_exc_index"].shape[0]
        assert g["coeff_re"].shape == (2, nc, 40) and g["coeff_re"].dtype == np.float32
        assert g["vertices"].dtype == np.float32
        for key in ("params", "split", "status", "n_unknowns", "solver_method", "solve_seconds", "max_rel_residual",
                    "mesh_quality"):
            assert key in g.attrs
        assert "triangles" not in g and "triangles" in f["designs/d000002"] and "rwg" in f["designs/d000002"]
        assert f["designs/d000003"].attrs["status"] == "failed" and "sigma_m2" not in f["designs/d000003"]
    # reopening: resumable, has_design
    with ShardWriter(path, prof) as w:
        assert w.has_design("d000001") and not w.has_design("d000009")
    ss = ShardSet([path])
    md = ss.read_design("d000000", with_coeff=True)
    assert md.status == "ok" and md.coeff.shape == (2, len(prof.coeff_excitations()), 40)
    assert np.allclose(md.coeff[0, 0].real, r1.coeff_loader(0, 0).real.astype(np.float32))
    assert ss.read_design("d000003").status == "failed"
    ss.close()


def test_interrupted_design_is_rewritten(tmp_path):
    prof = tiny_profile()
    path = tmp_path / "s.h5"
    with ShardWriter(path, prof) as w:
        w.f.require_group("designs/d000000").attrs["writing"] = 1               # simulated crash mid-write
    with ShardWriter(path, prof) as w:
        assert not w.has_design("d000000")
        w.write_design(fake_record(prof, "d000000"))
        assert w.has_design("d000000")


def test_truncated_shard_is_set_aside(tmp_path):
    """A shard cut off while being created (job killed at start, HDF5 'truncated file') must not fail the task."""
    prof = tiny_profile()
    path = tmp_path / "s.h5"
    with ShardWriter(path, prof) as w:
        pass
    raw = path.read_bytes()
    path.write_bytes(raw[:96])                                                  # what TRUBA left behind: eof = 96
    with pytest.raises(OSError):
        h5py.File(path, "r")
    with ShardWriter(path, prof) as w:
        w.write_design(fake_record(prof, "d000000"))
    assert len(list(tmp_path.glob("s.h5.truncated-*"))) == 1
    with h5py.File(path, "r") as f:
        assert "d000000" in f["designs"]


def test_large_unreadable_shard_is_not_touched(tmp_path):
    prof = tiny_profile()
    path = tmp_path / "s.h5"
    path.write_bytes(b"\0" * (200 * 1024))                                      # not HDF5, but too big to be empty
    with pytest.raises(OSError):
        ShardWriter(path, prof)
    assert path.stat().st_size == 200 * 1024 and not list(tmp_path.glob("*.truncated-*"))


def test_merge_rule_latest_round_wins_and_coeff_union(tmp_path):
    prof = tiny_profile()
    nf, ne = prof.n_freq, prof.n_exc
    m_a = np.zeros((nf, ne), np.uint8); m_a[0, :6] = 1
    m_b = np.zeros((nf, ne), np.uint8); m_b[0, 4:8] = 1; m_b[1, :2] = 1          # overlaps at exc 4, 5
    ra, rb = fake_record(prof, "d000000", seed=1, mask=m_a, round_=0), fake_record(prof, "d000000", seed=2, mask=m_b, round_=1)
    pa, pb = tmp_path / "a.h5", tmp_path / "b.h5"
    with ShardWriter(pa, prof, round_index=0) as w:
        w.write_design(ra)
    with ShardWriter(pb, prof, round_index=1) as w:
        w.write_design(rb)
    with ShardSet([pb, pa]) as ss:                                                # order of the list is irrelevant
        md = ss.read_design("d000000", with_coeff=True)
        assert md.n_groups == 2 and md.mask[0, :8].all() and md.mask[1, :2].all() and md.mask.sum() == 10
        sig_a = ra.sigma.reshape(nf, -1, 2)[0]
        sig_b = rb.sigma.reshape(nf, -1, 2)[0]
        s = md.sigma.reshape(nf, -1, 2)
        assert np.array_equal(s[0, 0], sig_a[0]) and np.array_equal(s[0, 5], sig_b[5])    # exc 5 labelled twice: round 1 wins
        assert np.array_equal(s[0, 7], sig_b[7]) and np.isnan(s[0, 9]).all()
        assert md.coeff is not None and set(md.coeff_exc_index) == set(prof.coeff_excitations())
    out = tmp_path / "merged.h5"
    assert merge_shards([pa, pb], out)["ok"] == 1
    with ShardSet([out]) as ss2:
        m2 = ss2.read_design("d000000")
        assert m2.mask.sum() == 10 and ss2.read_design("d000000").n_groups == 1
    rep = inspect_shards([pa, pb])
    assert rep["designs_unique"] == 1 and rep["designs_in_several_shards"] == 1 and rep["topology_consistent"]


def test_inspect_skips_shards_open_for_writing(tmp_path):
    import sys
    import time
    prof = tiny_profile()
    done, busy = tmp_path / "done.h5", tmp_path / "busy.h5"
    with ShardWriter(done, prof) as w:
        w.write_design(fake_record(prof, "d000000", seed=0, n=2000))
    with ShardWriter(busy, prof) as w:
        w.write_design(fake_record(prof, "d000001", seed=1, n=2000))
    # another process holds busy.h5 open for writing, like a running array task
    holder = subprocess.Popen([sys.executable, "-c", f"import h5py, time; f = h5py.File({str(busy)!r}, 'a'); "
                               "print('open', flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "open"
        rep = inspect_shards([done, busy])
        assert rep["designs_ok"] == 1 and [r["file"] for r in rep["shards"] if r.get("busy")] == ["busy.h5"]
    finally:
        holder.kill()
        holder.wait()
    time.sleep(0.1)
    assert inspect_shards([done, busy])["designs_ok"] == 2


def test_inspect_and_export(tmp_path):
    prof = tiny_profile()
    p = tmp_path / "s.h5"
    with ShardWriter(p, prof) as w:
        for i in range(3):
            w.write_design(fake_record(prof, f"d{i:06d}", seed=i, n=2000))
        w.write_design(DesignRecord("d000009", np.zeros(5), "train", "failed", "timeout"))
    rep = inspect_shards([p])
    assert rep["designs_ok"] == 3 and rep["designs_failed"] == 1 and rep["failures"][0]["reason"] == "timeout"
    assert rep["label_coverage_mean"] == 1.0 and rep["seconds_per_excitation"]["mean"] == pytest.approx(0.01, rel=1e-3)
    out = tmp_path / "drive"
    r = export_shards([p], out, coeff_freqs=[1], coeff_every=2, log=lambda m: None)
    assert r["bytes_out"] < r["bytes_in"]
    with ShardSet([out / "s.h5"]) as ss:
        md = ss.read_design("d000001", with_coeff=True)
        assert md.coeff.shape[0] == 2 and md.coeff.shape[1] == len(prof.coeff_excitations()[::2])
        assert np.isnan(md.coeff[0]).all() and np.isfinite(md.coeff[1]).all()     # only frequency 1 kept
        assert md.mask.all() and np.isfinite(md.sigma).all()                      # labels untouched
    # automatic frequency choice honours the size cap
    r2 = export_shards([p], tmp_path / "drive2", max_gb=1e-6, log=lambda m: None)
    assert len(r2["coeff_freqs"]) == 1


# ---------------------------------------------------------------------------------------------
# end to end (needs rka_solve with save_rwg / save_coefficients)
# ---------------------------------------------------------------------------------------------
def _find_solver(tmp_path_factory):
    import os
    cands = [os.environ.get("RKA_SOLVER_PATH")] + sorted(
        (str(p) for p in (REPO / "build").glob("*/apps/rka_solve/rka_solve")), key=lambda s: -Path(s).stat().st_mtime)
    probe = tmp_path_factory.mktemp("probe")
    from rka_py.geometry import generate, load_mesh
    generate("plate", {}, 0.05, str(probe / "p.msh"))
    job = {"mesh": {"file": str(probe / "p.msh")}, "frequency_hz": 1e9, "method": "mom", "solver": {"type": "direct"},
           "excitation": {"mode": "monostatic", "theta_deg": 0, "phi_deg": 0, "polarizations": ["theta"]},
           "outputs": {"save_currents": "none", "save_coefficients": [0], "save_rwg": True}}
    (probe / "j.json").write_text(json.dumps(job))
    for c in cands:
        if c and Path(c).is_file():
            r = subprocess.run([c, "--config", str(probe / "j.json"), "--output", str(probe / "o.h5")],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return c
    return None


@pytest.fixture(scope="module")
def solver(tmp_path_factory):
    s = _find_solver(tmp_path_factory)
    if s is None:
        pytest.skip("no rka_solve with outputs.save_rwg / save_coefficients available")
    return s


def test_end_to_end_tiny_run_selection_and_resume(tmp_path, solver):
    pytest.importorskip("gmsh")
    from rka_py.datagen import cli
    from rka_py.datagen.standin import standin_aircraft

    v, t = standin_aircraft(0.016)
    base = tmp_path / "base.npz"
    np.savez(base, v=v, t=t.astype(np.int32), info=json.dumps({"n_unknowns": 0}))
    prof = tiny_profile(frequencies_hz=[1.5e9], mesh_edge_m=0.016, phi_step=60.0, coeff_every=3)
    pj = tmp_path / "profile.json"
    pj.write_text(json.dumps(prof.to_dict()))
    man = tmp_path / "man.json"
    common = ["--profile", str(pj), "--base-mesh", str(base)]
    assert cli.main(["plan", *common, "--out", str(man), "--n-train", "2", "--n-val", "0", "--n-test", "1", "--n-ood", "0"]) == 0
    shard = tmp_path / "shards" / "s0.h5"
    env = {"RKA_SOLVER_PATH": solver}
    import os
    os.environ.update(env)
    run = ["run", *common, "--manifest", str(man), "--out", str(shard), "--threads", "2"]
    assert cli.main(run + ["--count", "2"]) == 0
    # resume: nothing is solved again
    assert cli.main(run + ["--count", "2"]) == 0
    with ShardSet([shard]) as ss:
        assert ss.design_ids() == ["d000000", "d000001"]
        md = ss.read_design("d000000", with_coeff=True)
        n = md.n_unknowns
        assert md.status == "ok" and n > 500 and md.mask.all() and np.isfinite(md.sigma).all()
        assert md.rwg is not None and md.rwg["edge_v0"].shape == (n,)
        assert md.vertices.shape[0] == v.shape[0] and np.array_equal(md.triangles, t)         # topology kept
        ce = prof.coeff_excitations()
        assert np.array_equal(md.coeff_exc_index, ce) and np.isfinite(md.coeff).all()
        assert np.all(md.t_exc[md.mask.astype(bool)] >= 0) and np.isfinite(md.setup_seconds).all()
        assert (md.sigma >= 0).all()
        # both designs share the topology (second has no own copy)
        assert ss.read_design("d000001").mesh_quality["valid"]
    with h5py.File(shard, "r") as f:
        assert "triangles" not in f["designs/d000001"] and f["topology/triangles"].shape[0] == t.shape[0]
    # selection round (own shard, round 1): 3 excitations of the not-yet-run test design + one re-simulated excitation
    # of d000000 -> the design appears in two shards and the readers merge by design id
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps([{"design_id": "d000002", "frequency_index": 0, "excitation_indices": [0, 2, 4]},
                               {"design_id": "d000000", "frequency_index": 0, "excitation_indices": [1]}]))
    shard2 = tmp_path / "shards" / "round1.h5"
    assert cli.main(["run", *common, "--manifest", str(man), "--out", str(shard2), "--selection", str(sel),
                     "--round", "1", "--threads", "2"]) == 0
    with ShardSet([shard, shard2]) as ss:
        assert set(ss.design_ids()) == {"d000000", "d000001", "d000002"}
        md = ss.read_design("d000002")
        assert md.mask.sum() == 3 and md.mask[0, [0, 2, 4]].all()            # mom hull: 3 phi x theta-pol
        s = md.sigma.reshape(1, -1, 2)
        assert np.isfinite(s[0, [0, 2, 4]]).all() and np.isnan(s[0, 1]).all()
        m0 = ss.read_design("d000000")
        assert m0.n_groups == 2 and m0.mask.all()
        assert np.allclose(m0.sigma, ss.read_design("d000000").sigma, equal_nan=True)
    rep = inspect_shards([shard, shard2], manifest=man)
    assert rep["designs_in_several_shards"] == 1 and rep["missing_ids"] == []


# ---------------------------------------------------------------------------------------------
# TRUBA scripts and small helpers
# ---------------------------------------------------------------------------------------------
def test_truba_dry_run_prints_sane_sbatch_commands():
    import os
    base = {k: v for k, v in os.environ.items() if k not in ("PARTITION", "CORE_LIMIT", "GEN_PARTITIONS")}
    # default `run`: a worker pool over the CPU partitions, each worker array sized by the core limit
    r = subprocess.run(["bash", str(REPO / "cluster/truba/dry_sbatch.sh")], capture_output=True, text=True,
                       env=dict(base, PROFILE="large", CORE_LIMIT="224"))
    assert r.returncode == 0, r.stderr
    cmd = [ln for ln in r.stderr.splitlines() if ln.startswith("[dry-run] sbatch")]
    assert [c.split(" -p ")[1].split()[0] for c in cmd] == ["orfoz", "hamsi", "barbun"]
    for c, cores, par in zip(cmd, (56, 56, 20), (4, 4, 11)):
        assert f"-c {cores} " in c and f"--array=0-59%{par}" in c and "POOL=1,PROCS_PER_TASK=4" in c
        assert "--chdir=/arf/scratch/" in c and "gen_shard.sbatch" in c and "--mem=24G" in c and "-t 1-00:00:00" in c
    assert "core limit 224 (set by hand)" in r.stdout and "--exclude" not in r.stderr
    r = subprocess.run(["bash", str(REPO / "cluster/truba/dry_sbatch.sh")], capture_output=True, text=True,
                       env=dict(base, PROFILE="large", CORE_LIMIT="224", GEN_PARTITIONS="barbun:20", EXCLUDE_NODES="barbun73"))
    cmd = [ln for ln in r.stderr.splitlines() if ln.startswith("[dry-run] sbatch")]
    assert len(cmd) == 1 and "-p barbun " in cmd[0] and "--exclude=barbun73" in cmd[0] and "--array=0-59%11" in cmd[0]
    # per-user submit limit (100 queued jobs): orfoz takes 60, hamsi is retried with 30, barbun ends at 7
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(["bash", str(REPO / "cluster/truba/dry_sbatch.sh")], capture_output=True, text=True,
                           env=dict(base, PROFILE="large", CORE_LIMIT="224", DRY_SUBMIT_LIMIT="100",
                                    DRY_COUNTER=os.path.join(td, "n")))
    assert r.returncode == 0, r.stderr
    cmd = [ln for ln in r.stderr.splitlines() if ln.startswith("[dry-run] sbatch")]
    assert [c.split("--array=")[1].split()[0] for c in cmd] == ["0-59%4", "0-29%4", "0-6%7"]
    assert "hamsi: per-user submit limit reached, retrying with 30 workers" in r.stdout
    assert "barbun: 7 workers of 20 cores" in r.stdout
    one = dict(base, PROFILE="large", CORE_LIMIT="160", PARTITION="barbun")   # the old single-partition array job
    r = subprocess.run(["bash", str(REPO / "cluster/truba/dry_sbatch.sh")], capture_output=True, text=True, env=one)
    assert r.returncode == 0, r.stderr
    cmd = [ln for ln in r.stderr.splitlines() if ln.startswith("[dry-run] sbatch")]
    assert len(cmd) == 1
    c = cmd[0]
    assert "--chdir=/arf/scratch/" in c and "-c 20" in c and "--array=0-59%8" in c and "-t 1-00:00:00" in c
    assert "-p barbun" in c and "gen_shard.sbatch" in c and "--mem=24G" in c and "POOL" not in c
    # the concurrent-core guard of config.sh
    bad = subprocess.run(["bash", "-c", f"source {REPO}/cluster/truba/config.sh"], capture_output=True, text=True,
                         env=dict(base, MAX_PARALLEL="9", CPUS="20", CORE_LIMIT="160",
                                  TRUBA_DIR=str(REPO / "cluster/truba")))
    assert bad.returncode != 0 and "160" in bad.stderr
    r = subprocess.run(["bash", str(REPO / "cluster/truba/submit_datagen.sh"), "pilot", "--dry-run"], capture_output=True,
                       text=True, env=base)
    assert r.returncode == 0 and "--array=0-2%3" in r.stderr                # pilot of the large profile: 3 tasks
    # more tasks than MaxArraySize: chunks of indices with TASK_OFFSET, the next chunk after the previous one
    r = subprocess.run(["bash", str(REPO / "cluster/truba/dry_sbatch.sh")], capture_output=True, text=True,
                       env=dict(one, DESIGNS_PER_TASK="2", MAX_ARRAY="100"))
    assert r.returncode == 0, r.stderr
    cmd = [ln for ln in r.stderr.splitlines() if ln.startswith("[dry-run] sbatch")]
    assert len(cmd) == 2 and "--array=0-99%8" in cmd[0] and "--array=0-19%8" in cmd[1]
    assert "--dependency=afterany:" in cmd[1] and "offset 100" in r.stdout


def test_committed_manifests_match_the_spec():
    m = read_manifest(REPO / "cluster/truba/manifests/large_v1.json")
    cnt = {s: sum(d["split"] == s for d in m["designs"]) for s in ("train", "val", "test", "ood")}
    assert cnt == {"train": 200, "val": 0, "test": 20, "ood": 20}
    assert Profile.from_dict(m["profile"]).to_dict() == PROFILES["large"].to_dict()
    lo, hi = np.array(m["param_lo"]), np.array(m["param_hi"])
    w = hi - lo
    for d in m["designs"]:
        x = np.array(d["params"])
        assert np.all(x >= lo - 0.15 * w - 1e-12) and np.all(x <= hi + 0.15 * w + 1e-12)
        assert np.all((x >= lo) & (x <= hi)) == (d["split"] != "ood") and d["labels"] is None
    p = read_manifest(REPO / "cluster/truba/manifests/pilot_v1.json")
    assert len(p["designs"]) == 330
    m2 = read_manifest(REPO / "cluster/truba/manifests/large2_v1.json")        # large_v1 re-solved, every current
    assert Profile.from_dict(m2["profile"]).to_dict() == PROFILES["large2"].to_dict()
    assert PROFILES["large2"].coeff_every == 1
    d2 = m2["designs"]
    ids2 = [d["id"] for d in d2]
    assert len(ids2) == 240 and len(set(ids2)) == 240
    assert set(ids2) == {f"d{i:06d}" for i in range(240)}
    assert {s: sum(d["split"] == s for d in d2) for s in ("train", "val", "test", "ood")} == \
        {"train": 200, "val": 0, "test": 20, "ood": 20}
    assert all(d["split"] in ("test", "ood") for d in d2[:40])               # eval designs solved first
    v1 = {d["id"]: d["params"] for d in m["designs"]}
    sp = {d["id"]: d["split"] for d in m["designs"]}
    assert all(np.allclose(d["params"], v1[d["id"]]) and d["split"] == sp[d["id"]] for d in d2)
    assert not any("coeff_offset" in d for d in d2)
    for d in d2:
        if d["split"] == "train":
            f = np.array(d["frequencies_hz"])
            assert f.size == 9 and f.min() >= 10e9 and f.max() <= 15e9 and (np.diff(f) > 0).all()
        else:
            assert "frequencies_hz" not in d


def test_austin_error_metric():
    from rka_py.datagen.baseline import austin_error
    phi = np.linspace(0, 180, 181)
    ref = -20 + 5 * np.cos(np.radians(phi) * 4)
    assert austin_error(phi, ref, phi, ref) == 0.0
    assert austin_error(phi, ref + 1.5, phi, ref) == pytest.approx(1.5)
    assert austin_error(phi, np.full_like(ref, -300.0), phi, ref) <= 80.0        # floored at max(ref) - 80 dB


def test_austin_phi_mapping(tmp_path):
    """Austin files use phi = 0 nose-on; load_austin returns them in our frame (phi = 0 tail-on), ascending."""
    from rka_py.datagen.baseline import load_austin
    phi = np.arange(0.0, 180.5, 0.5)
    db = -20.0 - phi / 10.0
    np.savetxt(tmp_path / "ref_rcs.IV.A.s1.f10.V.txt", np.c_[np.full_like(phi, 5.12e9), np.full_like(phi, 90.0), phi, db])
    p, d, _ = load_austin(tmp_path, "ref_rcs", "V", 5.12e9)
    assert np.all(np.diff(p) > 0) and p[0] == 0.0
    np.testing.assert_allclose(d, -20.0 - (180.0 - p) / 10.0)


# ---------------------------------------------------------------------------------------------
# per-design sampling: rotated current excitations, jittered frequencies
# ---------------------------------------------------------------------------------------------
def test_rotated_coefficients_cover_every_excitation():
    for k in (3, 4, 10, 20):
        p = get_profile("large2", coeff_every=k)
        base = get_profile("large", coeff_every=k).coeff_excitations()
        sets = [get_profile("large2", coeff_every=k, coeff_offset=o).coeff_excitations() for o in range(k)]
        assert np.array_equal(sets[0], base)                              # offset 0 = the plain set
        assert len({s.size for s in sets}) == 1                           # same count for every offset
        assert set(np.concatenate(sets).tolist()) == set(range(p.n_exc))  # together: every angle x polarization
        for s in sets:
            pol = s % p.n_pol
            assert 0 < (pol == 0).sum() and 0 < (pol == 1).sum()


def test_per_design_sampling_offsets_and_frequencies():
    from rka_py.datagen.sampling import design_profile
    prof = tiny_profile(frequencies_hz=[10e9, 11e9, 12e9, 13e9], coeff_every=4, coeff_rotate=True, freq_jitter=1.0)
    m = plan_designs(prof, n_train=16, n_val=4, n_test=4, n_ood=2, seed=3)
    assert m["policy"]["coeff_rotate"] and m["policy"]["freq_jitter"] == 1.0
    by = {}
    for d in m["designs"]:
        by.setdefault(d["split"], []).append(d)
    for sp, ds in by.items():
        offs = [d["coeff_offset"] for d in ds]
        assert all(0 <= o < 4 for o in offs)
        full = len(ds) // 4 * 4                                           # complete blocks use every offset once
        for b in range(0, full, 4):
            assert sorted(offs[b:b + 4]) == [0, 1, 2, 3]
    grid = np.asarray(prof.frequencies_hz)
    jit = by["train"] + by["val"]
    F = np.array([d["frequencies_hz"] for d in jit])
    assert F.shape == (20, 4) and (F >= grid[0]).all() and (F <= grid[-1]).all()
    assert (np.diff(F, axis=1) > 0).all() and np.all(np.abs(F - grid) <= 0.5e9 + 1)      # within each band
    for j in range(1, 3):                                                   # Latin hypercube: one design per stratum
        u = (F[:, j] - (grid[j] - 0.5e9)) / 1e9
        assert sorted(np.floor(u * 20).astype(int).tolist()) == list(range(20))
    assert all("frequencies_hz" not in d for d in by["test"] + by["ood"])  # test / ood keep the grid
    m2 = plan_designs(prof, n_train=16, n_val=4, n_test=4, n_ood=2, seed=3)
    assert m2["designs"] == m["designs"]                                    # deterministic
    d0 = jit[0]
    dp = design_profile(prof, d0)
    assert dp.frequencies_hz == d0["frequencies_hz"] and dp.coeff_offset == d0["coeff_offset"]
    assert design_profile(prof, {"id": "x"}) is prof
    plain = plan_designs(tiny_profile(), n_train=3, n_val=0, n_test=1, n_ood=0, seed=1)
    assert all("coeff_offset" not in d and "frequencies_hz" not in d for d in plain["designs"])


def test_end_to_end_rotated_and_jittered(tmp_path, solver):
    pytest.importorskip("gmsh")
    import os
    from rka_py.datagen import cli
    from rka_py.datagen.sampling import design_profile
    from rka_py.datagen.standin import standin_aircraft

    v, t = standin_aircraft(0.016)
    base = tmp_path / "base.npz"
    np.savez(base, v=v, t=t.astype(np.int32), info=json.dumps({"n_unknowns": 0}))
    prof = tiny_profile(frequencies_hz=[1.4e9, 1.6e9], mesh_edge_m=0.016, phi_step=60.0, coeff_every=2,
                        coeff_rotate=True, freq_jitter=1.0)
    pj = tmp_path / "profile.json"
    pj.write_text(json.dumps(prof.to_dict()))
    man = tmp_path / "man.json"
    common = ["--profile", str(pj), "--base-mesh", str(base)]
    assert cli.main(["plan", *common, "--out", str(man), "--n-train", "2", "--n-val", "0", "--n-test", "1",
                     "--n-ood", "0", "--id-offset", "500"]) == 0
    m = read_manifest(man)
    assert [d["id"] for d in m["designs"]] == ["d000500", "d000501", "d000502"]
    os.environ["RKA_SOLVER_PATH"] = solver
    shard = tmp_path / "shards" / "s0.h5"
    run = ["run", *common, "--manifest", str(man), "--out", str(shard), "--threads", "2"]
    assert cli.main(run) == 0
    assert cli.main(run) == 0                                               # resume: nothing solved again
    with h5py.File(shard, "r") as f:
        assert np.allclose(f.attrs["frequencies_hz"], prof.frequencies_hz)  # root keeps the nominal grid
        for d in m["designs"]:
            g = f[f"designs/{d['id']}"]
            dp = design_profile(prof, d)
            assert np.array_equal(g["coeff_exc_index"][()], dp.coeff_excitations())
            if d["split"] == "test":
                assert "frequencies_hz" not in g.attrs
            else:
                assert np.allclose(g.attrs["frequencies_hz"], d["frequencies_hz"])
            assert int(g.attrs.get("coeff_offset", 0)) == d["coeff_offset"]
            assert np.isfinite(g["coeff_re"][()]).all() and np.isfinite(g["sigma_m2"][()]).all()
    # the label really is at the design's own frequency: sigma differs from a nominal-grid solve
    jit = m["designs"][0]
    assert abs(jit["frequencies_hz"][0] - prof.frequencies_hz[0]) > 1e6
    merged = tmp_path / "merged.h5"
    merge_shards([shard], merged)
    with h5py.File(merged, "r") as f:
        assert np.allclose(f[f"designs/{jit['id']}"].attrs["frequencies_hz"], jit["frequencies_hz"])
    try:
        from rka_surrogate.data import RcsDataset
    except ImportError:
        return
    ds = RcsDataset(str(shard), {"preload": False}, splits=["train", "test"], mode="none")
    got = {des["id"]: des["freqs"] for des in ds.designs}
    assert np.allclose(got[jit["id"]], jit["frequencies_hz"]) and np.allclose(got["d000502"], prof.frequencies_hz)
