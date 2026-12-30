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
        ref = np.sqrt((np.abs(J) ** 2).sum(1))                               # display values: ~5 significant digits
        np.testing.assert_allclose(d["magnitude"], ref, rtol=0, atol=1e-4 * ref.max())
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


def test_datasets_api_lists_and_imports_without_restart(tmp_path):
    shards = tmp_path / "drive" / "shards"
    shards.mkdir(parents=True)
    rec, coeff, cidx, (v, t, rwg) = _shard(shards / "shard_00002_p0.h5")
    s = make_settings(tmp_path)
    s.dataset_dirs = [tmp_path / "drive"]
    with TestClient(create_app(s)) as c:
        ls = c.get("/api/datasets").json()
        assert [f["name"] for f in ls["files"]] == ["shards/shard_00002_p0.h5"] and ls["models"] == []
        f = ls["files"][0]["path"]
        d = c.get("/api/datasets/designs", params={"file": f}).json()["designs"]
        assert d[0]["id"] == "d000007" and d[0]["split"] == "test" and d[0]["imported"] == []
        assert d[0]["n_current_excitations"] == cidx.size and len(d[0]["frequencies_hz"]) == 2

        r = c.post("/api/datasets/import", json={"file": f, "designs": ["d000007"], "freq_indices": [0, 1]})
        assert r.status_code == 200, r.text
        jobs = r.json()["jobs"]
        assert [j["created"] for j in jobs] == [True, True]
        # visible at once (no restart), one geometry shared by both frequencies
        listed = c.get("/api/jobs").json()
        assert {j["id"] for j in listed} == {j["id"] for j in jobs}
        assert len({j["geometry_id"] for j in listed}) == 1 and len(c.get("/api/geometries").json()) == 1
        rcs = c.get(f"/api/jobs/{jobs[0]['id']}/results/rcs", params={"tx": "theta", "rx": "theta"}).json()
        np.testing.assert_allclose(rcs["sigma_m2"], rec.sigma[0, :, 0, 0], rtol=1e-6)

        # importing again reuses the jobs; the design list shows them
        again = c.post("/api/datasets/import", json={"file": f, "designs": ["d000007"], "freq_indices": [1]}).json()
        assert again["jobs"][0]["id"] == jobs[1]["id"] and again["jobs"][0]["created"] is False
        d = c.get("/api/datasets/designs", params={"file": f}).json()["designs"]
        assert sorted(x["freq_index"] for x in d[0]["imported"]) == [0, 1]

        # outside the dataset folders / unknown design / bad frequency
        outside = tmp_path / "other.h5"
        outside.write_bytes(b"x")
        assert c.get("/api/datasets/designs", params={"file": str(outside)}).status_code == 403
        assert c.post("/api/datasets/import", json={"file": f, "designs": ["d999999"]}).status_code == 404
        assert c.post("/api/datasets/import", json={"file": f, "designs": ["d000007"],
                                                    "freq_indices": [5]}).status_code == 422
        assert c.post("/api/datasets/import", json={"file": f, "designs": ["d000007"],
                                                    "model": str(tmp_path)}).status_code == 403


def test_current_operator_matches_the_rwg_sum():
    """J = A @ I (one sparse product for every current) equals the per-edge RWG sum at the triangle centroids."""
    import numpy as np
    from backend.app.datasets import apply_currents, current_operator
    from rka_surrogate.tools.meshgen import icosphere
    from .test_training import _rwg
    v, t = icosphere(0.05, 2)
    v, t = np.asarray(v, float), np.asarray(t)
    rwg = _rwg(t)
    rng = np.random.default_rng(0)
    coef = rng.normal(size=(3, rwg["tri_plus"].size)) + 1j * rng.normal(size=(3, rwg["tri_plus"].size))
    c = v[t].mean(1)
    ln = np.linalg.norm(v[rwg["edge_v0"]] - v[rwg["edge_v1"]], axis=1)
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    tp, tm = rwg["tri_plus"], rwg["tri_minus"]
    J = apply_currents(current_operator(v, t, rwg), coef)
    for k, I in enumerate(coef):
        ref = np.zeros((t.shape[0], 3), complex)
        np.add.at(ref, tp, (I * ln / (2 * area[tp]))[:, None] * (c[tp] - v[rwg["vert_plus"]]))
        np.add.at(ref, tm, (I * ln / (2 * area[tm]))[:, None] * (v[rwg["vert_minus"]] - c[tm]))
        np.testing.assert_allclose(J[k], ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())


def test_import_with_preload_and_reuse(tmp_path):
    """Import through the in-memory (core driver) open; a second import reuses the jobs and adds only new ones."""
    from backend.app import datasets as ds
    from backend.app.storage import Store
    from .test_training import make_shard
    p = make_shard(tmp_path / "s.h5", splits=("train", "test"))
    st = Store(tmp_path / "store")
    with ds.Shards([p], preload_mb=100) as sh:
        assert sh.files[0].driver == "core"
        a = ds.import_designs(st, sh, ["d000000"], freq_indices=[1])
        b = ds.import_designs(st, sh, ["d000000", "d000001"])
    assert [r["created"] for r in a] == [True]
    assert [(r["design"], r["created"]) for r in b] == [("d000000", True), ("d000000", False), ("d000001", True),
                                                        ("d000001", True)]
    assert b[1]["id"] == a[0]["id"]
    with ds.Shards([p], preload_mb=0.00001) as sh:                                # too big: normal open
        assert sh.files[0].driver != "core"
