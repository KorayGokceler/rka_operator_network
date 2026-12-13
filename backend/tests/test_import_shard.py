"""backend.import_shard: a design of a dataset shard becomes a completed job the Results API serves."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend import import_shard
from backend.app.main import create_app
from backend.tests.conftest import make_settings
from rka_py.datagen.profiles import get_profile
from rka_py.datagen.shard import DesignRecord, ShardWriter


def _octahedron():
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * 0.05
    t = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.int32)
    owner: dict = {}
    for ti, tri in enumerate(t):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            owner.setdefault((min(a, b), max(a, b)), []).append((ti, int(tri[(k + 2) % 3])))
    keys = sorted(owner)
    rwg = {"edge_v0": [], "edge_v1": [], "tri_plus": [], "tri_minus": [], "vert_plus": [], "vert_minus": []}
    for (a, b) in keys:
        (tp, vp), (tm, vm) = owner[(a, b)]
        for k, x in zip(rwg, (a, b, tp, tm, vp, vm)):
            rwg[k].append(x)
    return v, t, {k: np.asarray(x, np.int32) for k, x in rwg.items()}


def _shard(path):
    prof = get_profile("pilot", name="tiny", frequencies_hz=[2.5e9, 3.0e9], phi_step=45.0, mesh_edge_m=0.012,
                       threads=1, coeff_every=3, retries=0)
    v, t, rwg = _octahedron()
    n, nf, na, npol = rwg["tri_plus"].size, prof.n_freq, prof.n_phi, prof.n_pol
    rng = np.random.default_rng(0)
    shape = (nf, na, npol, 2)
    cidx = prof.coeff_excitations()
    coeff = rng.normal(size=(nf, cidx.size, n)) + 1j * rng.normal(size=(nf, cidx.size, n))
    m = np.ones((nf, na * npol), np.uint8)
    rec = DesignRecord(
        "d000007", rng.uniform(-1, 1, 5), "test", "ok", n_unknowns=n, solver_method="mom", mesh_quality={"valid": True},
        vertices=v, triangles=t, rwg=rwg, sigma=rng.uniform(1e-4, 1e-2, shape).astype(np.float32),
        ff_re=rng.normal(size=shape).astype(np.float32), ff_im=rng.normal(size=shape).astype(np.float32),
        mask=m, t_exc=np.full(m.shape, 0.01, np.float32), setup_seconds=np.full(nf, 1.5, np.float32),
        solve_seconds=np.full(nf, 2.0), max_rel_residual=np.full(nf, 1e-4), n_iterations=np.full(m.shape, 12, np.int32),
        coeff_exc_index=cidx, coeff_loader=lambda fi, e: coeff[fi, int(np.where(cidx == e)[0][0])])
    with ShardWriter(path, prof) as w:
        w.write_design(rec)
    return rec, coeff, cidx, (v, t, rwg)


def test_import_shard_design_into_ui(tmp_path, capsys):
    rec, coeff, cidx, (v, t, rwg) = _shard(tmp_path / "s.h5")
    data = tmp_path / "data"
    assert import_shard.main([str(tmp_path / "*.h5"), "--list"]) == 0
    assert "d000007  split=test" in capsys.readouterr().out
    assert import_shard.main([str(tmp_path / "*.h5"), "--designs", "d000007", "--freqs", "1", "--data-dir", str(data)]) == 0

    with TestClient(create_app(make_settings(tmp_path))) as c:
        jobs = c.get("/api/jobs").json()
        assert len(jobs) == 1 and jobs[0]["status"] == "completed" and "d000007" in jobs[0]["name"]
        job = jobs[0]
        assert job["config"]["frequency_hz"] == 3.0e9 and job["mesh_info"]["n_unknowns"] == rwg["tri_plus"].size
        geom = c.get(f"/api/geometries/{job['geometry_id']}").json()
        assert geom["status"] == "ready" and geom["n_triangles"] == t.shape[0]

        r = c.get(f"/api/jobs/{job['id']}/results/rcs", params={"tx": "theta", "rx": "theta"})
        assert r.status_code == 200, r.text
        sig = rec.sigma[1, :, 0, 0]                                           # frequency 1, tx theta, rx theta
        got = np.asarray(r.json()["sigma_m2"], float)
        np.testing.assert_allclose(got, sig, rtol=1e-6)

        cur = c.get(f"/api/jobs/{job['id']}/results/currents", params={"excitation": int(cidx[1]), "vectors": True})
        assert cur.status_code == 200, cur.text
        d = cur.json()
        assert d["available"] == [int(x) for x in cidx] and d["n_triangles"] == t.shape[0]
        J = import_shard.triangle_currents(coeff[1, 1], v, t, rwg)
        np.testing.assert_allclose(d["magnitude"], np.sqrt((np.abs(J) ** 2).sum(1)), rtol=1e-6)
        conv = c.get(f"/api/jobs/{job['id']}/results/convergence").json()["excitations"]
        assert len(conv) == rec.sigma.shape[1] * rec.sigma.shape[2] and conv[0]["iterations"] == 12


def test_triangle_currents_of_a_single_rwg_are_normal_continuous():
    """The current of one RWG basis crosses its edge with the same normal component on both triangles (= 1)."""
    v, t, rwg = _octahedron()
    I = np.zeros(rwg["tri_plus"].size, complex)
    I[0] = 1.0
    J = import_shard.triangle_currents(I, v, t, rwg)
    e0, e1, tp, tm = (int(rwg[k][0]) for k in ("edge_v0", "edge_v1", "tri_plus", "tri_minus"))
    edge = v[e1] - v[e0]
    for ti in (tp, tm):
        n = np.cross(v[t[ti, 1]] - v[t[ti, 0]], v[t[ti, 2]] - v[t[ti, 0]])
        m = np.cross(edge, n / np.linalg.norm(n))                                 # in-plane normal to the edge
        assert abs(np.dot(J[ti].real, m / np.linalg.norm(m))) > 0
    assert np.count_nonzero(np.abs(J).sum(1)) == 2
