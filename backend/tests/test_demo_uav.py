"""/api/demo/uav: shapes, checks, jobs and results of the parametric UAV, whose designs all have their own mesh.

A small shard (three designs, coarse meshes of the real mesher, made-up currents) and a tiny AB-UPT / RcsOperator run.
The predictions are compared with the training package's own data set and inference code on the same design.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import demo as dm
from backend.app import demo_uav as du
from backend.app.datasets import RWG_KEYS, triangle_currents
from backend.app.main import create_app
from backend.tests.conftest import make_settings
from backend.tests.test_demo import _write_shard

torch = pytest.importorskip("torch")
pytest.importorskip("gmsh")

from rka_py.geometry.uav import UAV_PARAM_NAMES, UAV_WIDE_GEOMETRY, UAV_WIDE_PARAMS, UavMesher, UavSpec  # noqa: E402

FREQ, EDGE, SCALE = 0.9e9, 0.024, 1.5
PHI = np.arange(0.0, 180.1, 10.0)
POLS = ["theta", "phi"]
SOLVED = [2, 7, 13]                      # angle indices with labels
DATA = {"token_budget": 96, "token_method": "auto", "interp_k": 4, "knn": 8, "sharp_deg": 30.0, "anchors": None,
        "n_anchor": 64, "geo_points": 200, "geo_supernodes": 50, "geo_max_degree": 8}
ABUPT = {"arch": "abupt", "dim": 16, "n_heads": 2, "n_blocks": 3, "cond_dim": 8, "head_dim": 16, "head_layers": 1,
         "query_chunk": 700}
RCS = {"dim": 16, "n_blocks": 1, "n_heads": 2, "cond_dim": 8, "head_dim": 16, "head_layers": 1, "rff_dim": 8,
       "backbone": "galerkin", "n_anchors": 0}


def _params(i: int) -> np.ndarray:
    base = UavSpec().to_dict()
    p = np.array([base[n] for n in UAV_PARAM_NAMES])
    p[UAV_PARAM_NAMES.index("span")] += 0.1 * i
    p[UAV_PARAM_NAMES.index("camera_d")] = 0.0 if i % 2 else 0.05
    return p


def _write_uav(path: Path, n: int = 3) -> None:
    from rka_surrogate.rwg import build_rwg_topology
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    mesher = UavMesher(EDGE, SCALE, clean=True)
    na, npol = PHI.size, len(POLS)
    with h5py.File(path, "w") as f:
        f.attrs.update(format="rka-surrogate", format_version=1, family="uav-34-wide", profile_name="uav2",
                       base_geometry=UAV_WIDE_GEOMETRY,
                       profile_json=json.dumps({"base_geometry": UAV_WIDE_GEOMETRY, "scale": SCALE, "mesh_edge_m": EDGE}),
                       param_names=[p.name for p in UAV_WIDE_PARAMS], param_lo=[p.lo for p in UAV_WIDE_PARAMS],
                       param_hi=[p.hi for p in UAV_WIDE_PARAMS], frequencies_hz=[FREQ],
                       theta_deg=np.full(na, 85.0), phi_deg=PHI, polarizations=POLS)
        for i in range(n):
            v, t = mesher.mesh(_params(i))
            rwg = build_rwg_topology(t)
            m = rwg["tri_plus"].size
            g = f.create_group(f"designs/d{i:06d}")
            g.attrs.update(status="ok", split="val" if i == 1 else "train", params=_params(i), n_unknowns=m)
            g["vertices"], g["triangles"] = v.astype(np.float32), t.astype(np.int32)
            for k in RWG_KEYS:
                g[f"rwg/{k}"] = rwg[k]
            mask = np.zeros((1, na, npol), np.uint8)
            mask[:, SOLVED] = 1
            g["label_mask"] = mask.reshape(1, -1)
            exc = np.flatnonzero(mask[0].ravel())
            g["coeff_exc_index"] = exc.astype(np.int32)
            g["n_iterations"] = np.where(mask.reshape(1, -1) > 0, 9, -1).astype(np.int32)
            F = rng.normal(size=(2, 1, na, npol, 2)).astype(np.float32) * mask[None, ..., None]
            g["far_field_re"], g["far_field_im"] = F[0], F[1]
            g["sigma_m2"] = (4 * np.pi * (F ** 2).sum(0)).astype(np.float32)
            c = rng.normal(size=(2, 1, exc.size, m)).astype(np.float16)
            g["coeff_re"], g["coeff_im"] = c[0], c[1]


def _save_run(run: Path, cfg: dict) -> str:
    from rka_surrogate.config import resolve_derived, to_plain
    from rka_surrogate.inference import build_model
    cfg = to_plain(resolve_derived(cfg))
    torch.manual_seed(0)
    model = build_model(cfg["model"])
    for p in model.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save({"hyper_parameters": {"cfg": cfg}, "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               run / "best-epoch=0-val_loss=1.0000.ckpt")
    return str(run.resolve())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("demouav")
    shard = root / "shards" / "uav_small.h5"
    _write_uav(shard)
    runs = {"abupt": _save_run(root / "models" / "abupt", {"data": dict(DATA, shards=str(shard)), "model": dict(ABUPT)}),
            "rcs": _save_run(root / "models" / "rcs", {"data": dict(DATA, shards=str(shard)), "model": dict(RCS)}),
            "foreign": _save_run(root / "models" / "foreign", {"data": dict(DATA, shards="/gone/prime.h5"), "model": dict(ABUPT)})}
    return dict(root=root, shard=str(shard.resolve()), runs=runs)


@pytest.fixture(scope="module")
def client(world, tmp_path_factory):
    s = make_settings(tmp_path_factory.mktemp("app"), dataset_dirs=[world["root"] / "shards"], model_dirs=[world["root"] / "models"])
    dm._SERVICES.clear()
    with TestClient(create_app(s)) as c:
        c.uav = lambda: du.get_uav(dm.get_service(s))
        yield c
    dm._SERVICES.clear()


@pytest.fixture(scope="module")
def fam(client):
    fams = client.get("/api/demo/families").json()["families"]
    assert len(fams) == 1
    return fams[0]


def _wait(client, job, until=lambda j: j["state"] != "running", timeout=90.0):
    t0 = time.monotonic()
    while not until(job):
        assert time.monotonic() - t0 < timeout, job
        time.sleep(0.05)
        job = client.get(f"/api/demo/uav/jobs/{job['id']}").json()
    return job


def _compute(client, fam, params, model, who="t", **kw):
    r = client.post("/api/demo/uav/compute", json={"family": fam["id"], "params": params, "model": model, "frequency_hz": FREQ,
                                                   "pol": "theta", "step_deg": 30, "client": who, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def _design(client, fam, did):
    ds = client.get(f"/api/demo/uav/families/{fam['id']}/designs").json()["designs"]
    return next(d for d in ds if d["id"] == did)


# ------------------------------------------------------------------------------------------------ family, parameters
def test_family_is_described_with_real_defaults_and_groups(client, world, fam):
    assert fam["kind"] == "remesh" and fam["n_designs"] == 3 and fam["name"] == "İHA, 0.9 GHz"
    assert [p["name"] for p in fam["params"]] == list(UAV_PARAM_NAMES)
    assert {p["group"] for p in fam["params"]} == set(du.GROUPS)
    assert sum(len(v) for v in du.GROUPS.values()) == 34
    assert fam["default_design"] == "d000001"                         # the only validation design
    by = {p["name"]: p for p in fam["params"]}
    assert by["span"]["default"] == pytest.approx(2.1) and by["span"]["display_scale"] == SCALE
    assert by["twist_deg"]["display_scale"] == 1.0 and by["camera_d"]["none_below"] == pytest.approx(0.035)
    # models of other data are not offered and not accepted
    assert {m["path"] for m in fam["models"]} == {world["runs"]["abupt"], world["runs"]["rcs"]} and fam["other_models"] == []
    r = client.post("/api/demo/uav/compute", json={"family": fam["id"], "model": world["runs"]["foreign"], "frequency_hz": FREQ})
    assert r.status_code == 422 and "başka bir veri setiyle" in r.json()["detail"]


def test_the_morph_routes_refuse_a_family_without_base_mesh(client, fam):
    assert client.get(f"/api/demo/families/{fam['id']}/mesh.bin").status_code == 422
    assert client.post("/api/demo/morph", json={"family": fam["id"], "params": {}}).status_code == 422


def test_family_key_does_not_depend_on_the_first_design(world, tmp_path):
    m = dm.read_shard_meta(world["shard"])
    assert m.remesh == {"base_geometry": UAV_WIDE_GEOMETRY, "scale": SCALE, "mesh_edge_m": EDGE}
    other = tmp_path / "part.h5"
    with h5py.File(world["shard"], "r") as a, h5py.File(other, "w") as b:
        b.attrs.update(a.attrs)
        a.copy("designs/d000002", b.require_group("designs"))
        a.copy("designs/d000002/triangles", b.require_group("topology"))      # a shared topology of another design
        a.copy("designs/d000002/rwg", b["topology"])
    assert dm.family_key(dm.read_shard_meta(str(other))) == dm.family_key(m)


def test_designs_to_start_from_and_solver_results(client, fam, world):
    ds = client.get(f"/api/demo/uav/families/{fam['id']}/designs", params={"model": world["runs"]["abupt"]}).json()["designs"]
    assert [(d["id"], d["split"]) for d in ds] == [("d000000", "train"), ("d000001", "val"), ("d000002", "train")]
    r = client.get(f"/api/demo/uav/families/{fam['id']}/designs/d000001").json()
    p = r["results"][0]["pols"]["phi"]
    assert p["phi_deg"] == [20.0, 70.0, 130.0] and p["current"] == [True] * 3
    with h5py.File(world["shard"], "r") as f:
        s = f["designs/d000001/sigma_m2"][0, SOLVED, 1, 1]
    assert p["co_dbsm"] == pytest.approx(10 * np.log10(s), abs=1e-3)
    assert client.get(f"/api/demo/uav/families/{fam['id']}/designs/d9").status_code == 404


def test_random_design_is_buildable(client, fam):
    for seed in range(8):
        p = client.get(f"/api/demo/uav/families/{fam['id']}/random", params={"seed": seed}).json()["params"]
        assert set(p) == set(UAV_PARAM_NAMES) and not UavMesher(EDGE, SCALE).spec(p).problems()


# ------------------------------------------------------------------------------------------------ shape, check
def test_shape_follows_the_sliders(client, fam):
    def span(p):
        r = client.post("/api/demo/uav/shape", json={"family": fam["id"], "params": p, "client": "a"})
        assert r.status_code == 200
        meta, a = dm.unpack(r.content)
        v, t = a["vertices"].reshape(-1, 3), a["triangles"].reshape(-1, 3)
        assert v.shape[0] == meta["n_vertices"] and t.shape[0] == meta["n_triangles"] and t.max() < v.shape[0]
        return np.ptp(v[:, 1])
    p = _design(client, fam, "d000001")["params"]
    assert span(dict(p, span=2.4)) - span(dict(p, span=1.6)) == pytest.approx(0.8 * SCALE, abs=1e-3)


@pytest.mark.parametrize("change, text", [
    ({"prop_d": 0.28, "pylon_h": 0.05}, "Pervane kuyruk borusuna değiyor"),
    ({"camera_d": 0.05, "camera_x": 0.70, "fuse_height": 0.25, "nose_fullness": 0.5}, None),
    ({"te_sweep_deg": 20.0, "prop_d": 0.28}, "Pervane kanada değiyor"),
])
def test_invalid_combinations_get_a_short_message(client, fam, change, text):
    p = dict(_design(client, fam, "d000001")["params"], **change)
    problems = UavMesher(EDGE, SCALE).spec(p).problems()
    for url in ("shape", "check"):
        r = client.post(f"/api/demo/uav/{url}", json={"family": fam["id"], "params": p, "client": "a"})
        assert r.status_code == (422 if problems else 200)
        if text:
            assert text in r.json()["detail"]
    for x in problems:
        assert x in du.PROBLEMS, "every reason has a text for the page"


def test_every_reason_of_the_geometry_code_has_a_text():
    import inspect
    import re
    src = inspect.getsource(UavSpec.problems)
    assert set(re.findall(r'append\("([^"]+)"\)', src)) == set(du.PROBLEMS)


def test_check_reports_parts_that_do_not_touch(client, fam, monkeypatch):
    p = dict(_design(client, fam, "d000001")["params"], span=2.31)
    r = client.post("/api/demo/uav/check", json={"family": fam["id"], "params": p, "client": "a"}).json()
    assert r == {"ok": True, "error": None}
    u = client.uav()
    monkeypatch.setattr(u.meshes, "call", lambda *a, **k: ({"ok": False, "kind": "apart"}, None, None))
    p["span"] = 2.32
    r = client.post("/api/demo/uav/check", json={"family": fam["id"], "params": p, "client": "a"}).json()
    assert r == {"ok": False, "error": "Bu ölçülerle parçalar birbirine değmiyor"}


def test_a_worker_reports_loose_parts():
    from backend.app import uav_worker as w
    import rka_py.geometry.uav as U
    req = {"op": "check", "params": _params(1).tolist(), "base_geometry": UAV_WIDE_GEOMETRY, "scale": SCALE, "mesh_edge_m": EDGE,
           "edge_m": 0.06}

    def loose(*a, **k):
        raise RuntimeError("UAV union gave 2 volumes")
    real, U.generic_uav = U.generic_uav, loose
    try:
        head, body = w.answer(req)
        assert head["kind"] == "apart" and body == b""
        assert w.answer(dict(req, op="mesh"))[0]["kind"] == "apart"
    finally:
        U.generic_uav = real


def test_outdated_shape_requests_are_dropped(client, fam, monkeypatch):
    u = client.uav()
    calls, gate = [], threading.Event()

    def call(req, *a, **k):
        calls.append(req["params"][0])
        gate.wait(5)
        return {"ok": True, "seconds": 0.0}, np.zeros((3, 3), np.float32), np.array([[0, 1, 2]], np.int32)
    monkeypatch.setattr(u.shapes, "call", call)
    p = _design(client, fam, "d000001")["params"]
    out = {}

    def ask(i):
        try:
            out[i] = u.shape(fam["id"], dict(p, span=2.0 + 0.01 * i), "same")
        except dm.Cancelled:
            out[i] = None
    ts = []
    for i in range(1, 6):
        ts.append(threading.Thread(target=ask, args=(i,)))
        ts[-1].start()
        time.sleep(0.05)
    gate.set()
    for t in ts:
        t.join(10)
    assert calls == pytest.approx([2.01, 2.05])                 # the running one and the newest
    assert out[5] is not None and [out[i] for i in (2, 3, 4)] == [None] * 3


# ------------------------------------------------------------------------------------------------ jobs and results
def _expected(run: str, shard: str, did: str, phis, pol: int):
    """(coefficients of the first wave, sigma) from the training package alone."""
    from rka_surrogate.data import RcsDataset, collate
    from rka_surrogate.inference import inference_data_cfg, load_model, model_forward
    model, cfg = load_model(run)
    ds = RcsDataset(shard, inference_data_cfg(cfg), splits=["train", "val"], mode="eval", with_coefficients=False)
    i = next(i for i, (d, _) in enumerate(ds.items) if ds.designs[d]["id"] == did)
    b = collate([ds[i]])
    n, k = b["rwg_mask"].shape[1], len(phis)
    b.update(exc_theta=torch.full((1, k), 85.0), exc_phi=torch.tensor([phis], dtype=torch.float32),
             exc_pol=torch.full((1, k), pol), exc_mask=torch.ones((1, k), dtype=torch.bool), exc_id=torch.arange(k)[None],
             sigma=torch.zeros(1, k, 2), F_re=torch.zeros(1, k, 2), F_im=torch.zeros(1, k, 2),
             coef_re=torch.zeros(1, 1, n), coef_im=torch.zeros(1, 1, n), coef_mask=torch.ones((1, 1), dtype=torch.bool))
    with torch.no_grad():
        o = model_forward(model, b)
    return o["coeff"][0, 0].numpy(), o["sigma"][0].double().numpy()


@pytest.mark.parametrize("kind", ["abupt", "rcs"])
def test_data_set_design_matches_the_training_code(client, fam, world, kind):
    run, d = world["runs"][kind], _design(client, fam, "d000001")
    j = _wait(client, _compute(client, fam, d["params"], run))
    assert j["state"] == "done" and j["design"] == "d000001" and j["n_unknowns"] == d["n_unknowns"], j
    # the cut holds its own grid and the solved angles, in ascending order
    assert j["cut"]["phi_deg"] == sorted({*np.arange(0.0, 181.0, 30.0), 20.0, 70.0, 130.0})
    assert j["cut"]["done"] == j["cut"]["total"] == 10
    coef, sigma = _expected(run, world["shard"], "d000001", [70.0, *j["cut"]["phi_deg"]], 0)
    assert j["cut"]["co_dbsm"] == pytest.approx(10 * np.log10(sigma[1:, 0]), abs=0.02)
    assert j["cut"]["cross_dbsm"] == pytest.approx(10 * np.log10(sigma[1:, 1]), abs=0.02)

    r = client.post("/api/demo/uav/current", json={"key": j["key"], "model": run, "frequency_hz": FREQ, "phi_deg": 70.0, "pol": "theta"})
    meta, a = dm.unpack(r.content)
    with h5py.File(world["shard"], "r") as f:
        g = f["designs/d000001"]
        v, t, rwg = g["vertices"][:].astype(np.float64), g["triangles"][:].astype(np.int64), {k: g[f"rwg/{k}"][:] for k in RWG_KEYS}
        slot = list(g["coeff_exc_index"]).index(7 * 2)
        c_ref = g["coeff_re"][0, slot].astype(np.float64) + 1j * g["coeff_im"][0, slot]
    jm, jr = (triangle_currents(c, v, t, rwg) for c in (coef, c_ref))
    mag = lambda x: np.sqrt((np.abs(x) ** 2).sum(1))                                      # noqa: E731
    for name, ref, m in (("current", mag(jm), meta["current"]), ("ref_current", mag(jr), meta["reference"]["current"]),
                         ("diff_current", mag(jm - jr), meta["diff"])):
        assert m["max"] == pytest.approx(ref.max(), rel=2e-3)
        assert np.allclose(a[name].astype(np.float64) * m["max"], ref, atol=2e-3 * ref.max()), name
    assert meta["sigma_dbsm"] == pytest.approx(10 * np.log10(sigma[0, 0]), abs=0.02)
    assert meta["reference"]["design"] == "d000001"
    # an angle the solver has not solved: the model alone
    r = client.post("/api/demo/uav/current", json={"key": j["key"], "model": run, "frequency_hz": FREQ, "phi_deg": 80.0, "pol": "theta"})
    meta, a = dm.unpack(r.content)
    assert set(a) == {"current"} and meta["reference"] is None and meta["diff"] is None


def test_new_design_gets_the_real_mesh_of_the_data_set(client, fam, world):
    p = dict(_design(client, fam, "d000001")["params"], span=2.2, htail_span=0.6)
    j = _wait(client, _compute(client, fam, p, world["runs"]["abupt"]))
    assert j["state"] == "done" and j["design"] is None and list(j["stages"])[:2] == ["queue", "mesh"]
    v, t = UavMesher(EDGE, SCALE, clean=True).mesh(p)
    r = client.get(f"/api/demo/uav/meshes/{j['key']}.bin", headers={"accept-encoding": "identity"})
    import gzip
    mv, mt = du.decode_mesh(gzip.compress(r.content))                 # the test client has unpacked it
    assert mt.shape == t.shape
    step = np.ptp(v, axis=0).max() / 65535
    assert np.abs(mv[mt] - v[t]).max() < 0.51 * step + 1e-6           # same triangles in the same order
    from rka_surrogate.rwg import build_rwg_topology
    assert j["n_unknowns"] == build_rwg_topology(t)["tri_plus"].size
    keys = [d["key"] for d in client.get(f"/api/demo/uav/families/{fam['id']}/finished").json()["designs"]]
    assert keys[0] == j["key"]


def test_angle_and_polarisation_can_change_while_a_job_runs(client, fam, world):
    p = _design(client, fam, "d000002")["params"]
    a = _compute(client, fam, p, world["runs"]["abupt"], step_deg=5)
    b = _compute(client, fam, p, world["runs"]["abupt"], pol="phi", step_deg=45)
    done = _wait(client, b)
    if a["state"] == "running" and b["id"] == a["id"]:
        assert done["cut"]["pol"] == "phi"
    assert done["state"] == "done" and set(np.arange(0.0, 181.0, 45.0)) <= set(done["cut"]["phi_deg"])
    # everything but the cut is kept: only the new polarisation is computed
    again = _wait(client, _compute(client, fam, p, world["runs"]["abupt"], pol="phi", step_deg=45))
    assert again["state"] == "done" and "geometry" not in again["stages"] and "currents" not in again["stages"]


def test_cancel_stops_the_mesh_process(client, fam, world):
    p = dict(_design(client, fam, "d000001")["params"], span=1.9)
    j = _compute(client, fam, p, world["runs"]["abupt"], who="c")
    _wait(client, j, lambda s: s["stage"] == "mesh")
    r = client.post(f"/api/demo/uav/jobs/{j['id']}/cancel").json()
    j = _wait(client, r)
    assert j["state"] == "cancelled" and not j["ready"] and j["error"] is None
    # the next job starts a new process
    assert _wait(client, _compute(client, fam, p, world["runs"]["abupt"], who="c"))["state"] == "done"


def test_without_a_model_only_solver_results_are_shown(client, fam):
    d = _design(client, fam, "d000000")
    r = client.post("/api/demo/uav/compute", json={"family": fam["id"], "params": dict(d["params"], span=2.15), "frequency_hz": FREQ})
    assert r.status_code == 422 and r.json()["detail"] == "Bu veri seti için eğitilmiş model yok"
    j = _wait(client, _compute(client, fam, d["params"], None))
    assert j["state"] == "done" and j["ready"] and j["cut"] is None
    r = client.post("/api/demo/uav/current", json={"key": j["key"], "frequency_hz": FREQ, "phi_deg": 130.0, "pol": "phi"})
    meta, a = dm.unpack(r.content)
    assert set(a) == {"ref_current"} and meta["current"] is None and meta["diff"] is None
    r = client.post("/api/demo/uav/current", json={"key": j["key"], "frequency_hz": FREQ, "phi_deg": 30.0, "pol": "phi"})
    assert dm.unpack(r.content)[1] == {}


def test_only_the_last_designs_stay_in_memory(client, fam, world, monkeypatch):
    monkeypatch.setattr(du, "KEEP_DESIGNS", 2)
    run, u = world["runs"]["abupt"], client.uav()
    u.designs.clear()
    js = [_wait(client, _compute(client, fam, _design(client, fam, d)["params"], run, step_deg=0)) for d in ("d000000", "d000001", "d000002")]
    assert list(u.designs) == [js[1]["key"], js[2]["key"]] and len(u.states) <= du.KEEP_STATES
    r = client.post("/api/demo/uav/current", json={"key": js[0]["key"], "model": run, "frequency_hz": FREQ, "phi_deg": 0, "pol": "theta"})
    assert r.status_code == 404 and "yeniden hesaplayın" in r.json()["detail"]
    # a design that is asked for again becomes the newest
    _wait(client, _compute(client, fam, _design(client, fam, "d000001")["params"], run, step_deg=0))
    assert list(u.designs) == [js[2]["key"], js[1]["key"]]
    # latents that left the device are built again on demand
    u.states.clear()
    r = client.post("/api/demo/uav/current", json={"key": js[2]["key"], "model": run, "frequency_hz": FREQ, "phi_deg": 0, "pol": "theta"})
    assert r.status_code == 200


def test_cut_angles_cover_the_range_early():
    a = du.cut_angles(0.0, 180.0, 1.0, [17.4, 20.0])
    assert a[:4] == [17.4, 20.0, 0.0, 128.0] and len(a) == 182 and sorted(a)[-1] == 180.0
    assert max(np.diff(sorted(a[:26]))) <= 32
    assert du.cut_angles(0.0, 180.0, 0.0, [5.0]) == [5.0]


def test_a_morph_family_next_to_it_is_unchanged(tmp_path, world):
    """Both kinds side by side: the aircraft family still has its base mesh and sliders."""
    import shutil
    shards = tmp_path / "mixed"
    _write_shard(shards / "tiny.h5", n_designs=3)
    shutil.copy(world["shard"], shards / "uav.h5")
    dm._SERVICES.clear()
    with TestClient(create_app(make_settings(tmp_path, dataset_dirs=[shards]))) as c:
        fams = {f["kind"]: f for f in c.get("/api/demo/families").json()["families"]}
        assert set(fams) == {"morph", "remesh"}
        r = c.post("/api/demo/morph", json={"family": fams["morph"]["id"], "params": {"sweep_deg": 2.0}})
        assert r.status_code == 200 and dm.unpack(r.content)[0]["n_triangles"] == fams["morph"]["n_triangles"]
        assert c.get(f"/api/demo/uav/families/{fams['morph']['id']}/designs").status_code == 404
