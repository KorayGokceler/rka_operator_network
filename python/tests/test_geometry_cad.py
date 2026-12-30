"""CAD (STEP / IGES) import: units, healing, solid fusion, mesh-level hole repair."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from rka_py.geometry import (  # noqa: E402
    check_orientation,
    generate,
    import_cad,
    load_mesh,
    mesh_stats,
    mesh_threads,
    remesh_cad,
    repair_mesh,
    signed_volume,
)
from rka_py.geometry import cad as cadmod  # noqa: E402

PYTHON_DIR = str(Path(__file__).resolve().parents[1])
# Austin PRIME IGES, not stored in the repository: set RKA_TEST_CAD to its path to run the tests that need it.
AUSTIN = Path(os.environ.get("RKA_TEST_CAD") or "not-set")


def _write(path: Path, build) -> Path:
    """Build an OCC model with ``build(occ)`` and write it (gmsh writes STEP/IGES in millimetres)."""
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _extent(v: np.ndarray) -> np.ndarray:
    return v.max(axis=0) - v.min(axis=0)


def test_step_box_is_converted_to_metres(tmp_path):
    f = _write(tmp_path / "box.step", lambda occ: occ.addBox(0, 0, 0, 20, 30, 40))  # mm
    v, t, rep = import_cad(str(f), 0.01)
    assert _extent(v) == pytest.approx([0.02, 0.03, 0.04], abs=1e-9)
    st = mesh_stats(v, t)
    assert st["closed"] and rep["closed"] and rep["format"] == "STEP"
    assert signed_volume(v, t) == pytest.approx(0.02 * 0.03 * 0.04, rel=1e-9)  # outward orientation
    assert check_orientation(v, t)["outward"] is True
    assert "mm" in rep["units_note"] and rep["n_filled_holes"] == 0 and rep["warnings"] == []
    # a healthy solid needs neither healing nor further ladder rungs
    assert len(rep["attempts"]) == 1 and rep["attempts"][0]["ok"] and rep["tolerance_mm"] is None
    assert st["max_edge_m"] <= 0.0125


def test_scale_is_an_extra_multiplier(tmp_path):
    f = _write(tmp_path / "box.stp", lambda occ: occ.addBox(0, 0, 0, 20, 30, 40))
    v, t, rep = import_cad(str(f), 0.02, scale=10.0)
    assert _extent(v) == pytest.approx([0.2, 0.3, 0.4], abs=1e-9)
    assert rep["scale"] == 10.0 and rep["closed"]
    with pytest.raises(ValueError):
        import_cad(str(f), 0.02, scale=0.0)
    with pytest.raises(ValueError):
        import_cad(str(f), -1.0)
    with pytest.raises(ValueError):
        import_cad(str(tmp_path / "x.dat"), 0.1)


def test_overlapping_solids_are_fused(tmp_path):
    def build(occ):
        occ.addBox(0, 0, 0, 100, 100, 100)
        occ.addBox(50, 0, 0, 100, 100, 100)  # overlaps the first by half
    f = _write(tmp_path / "two.step", build)
    v, t, rep = import_cad(str(f), 0.03)
    st = mesh_stats(v, t)
    assert rep["n_solids"] == 2 and rep["fused_solids"] == 2
    assert st["closed"] and st["non_manifold_edges"] == 0 and rep["closed"]
    # no internal faces: enclosed volume and area are those of the union 150 x 100 x 100 mm
    assert signed_volume(v, t) == pytest.approx(0.15 * 0.1 * 0.1, rel=1e-9)
    from rka_py.geometry import triangle_areas
    assert triangle_areas(v, t).sum() == pytest.approx(2 * (0.15 * 0.1 + 0.15 * 0.1 + 0.1 * 0.1), rel=1e-9)
    assert any("birleştirildi" in w for w in rep["warnings"])


def test_touching_solids_have_no_internal_face(tmp_path):
    def build(occ):
        occ.addBox(0, 0, 0, 100, 100, 100)
        occ.addBox(100, 0, 0, 100, 100, 100)  # shares one face
    f = _write(tmp_path / "touch.step", build)
    v, t, rep = import_cad(str(f), 0.04)
    assert rep["closed"] and signed_volume(v, t) == pytest.approx(0.2 * 0.1 * 0.1, rel=1e-9)


def test_iges_in_fresh_process(tmp_path):
    """IGES (unsewn trimmed faces, no solid) must import in a fresh process, in metres, closed."""
    f = _write(tmp_path / "ball.igs", lambda occ: occ.addSphere(0, 0, 0, 500))  # radius 0.5 m
    code = (
        "import sys, json; sys.path.insert(0, sys.argv[1]);"
        "from rka_py.geometry import import_cad, mesh_stats, signed_volume;"
        "v, t, rep = import_cad(sys.argv[2], 0.1);"
        "st = mesh_stats(v, t);"
        "print(json.dumps({'ext': (v.max(0) - v.min(0)).tolist(), 'closed': st['closed'], "
        "'vol': signed_volume(v, t), 'rep': rep}))"
    )
    out = subprocess.run([sys.executable, "-c", code, PYTHON_DIR, str(f)], capture_output=True, text=True,
                         check=True, timeout=120).stdout.strip().splitlines()[-1]
    res = json.loads(out)
    assert res["closed"] and res["rep"]["closed"] and res["rep"]["format"] == "IGES"
    assert res["ext"] == pytest.approx([1.0, 1.0, 1.0], rel=1e-2)
    assert res["vol"] == pytest.approx(4 / 3 * np.pi * 0.5 ** 3, rel=0.03)
    assert res["rep"]["healed"] and res["rep"]["attempts"][0]["ok"]


def test_iges_box_extension_variants(tmp_path):
    f = _write(tmp_path / "b.iges", lambda occ: occ.addBox(0, 0, 0, 100, 50, 30))
    v, t, rep = import_cad(str(f), 0.02)
    assert rep["closed"] and _extent(v) == pytest.approx([0.1, 0.05, 0.03], abs=1e-6)


def test_no_heal_runs_single_plain_attempt(tmp_path):
    f = _write(tmp_path / "b.igs", lambda occ: occ.addBox(0, 0, 0, 100, 50, 30))
    v, t, rep = import_cad(str(f), 0.02, heal=False)
    assert rep["healed"] is False and rep["tolerance_mm"] is None and len(rep["attempts"]) == 1


def test_open_surface_reports_efie_warning(tmp_path):
    # a box missing one face: cannot be closed (the opening is far above the hole-filling limit)
    def build(occ):
        occ.addBox(0, 0, 0, 100, 100, 100)
        occ.remove([(3, 1)], recursive=False)
        occ.remove([(2, 6)], recursive=False)
    f = _write(tmp_path / "open.igs", build)
    v, t, rep = import_cad(str(f), 0.02)
    assert not rep["closed"] and rep["remaining_boundary_edges"] > 0
    assert any("EFIE" in w and "kapalı değil" in w for w in rep["warnings"])
    assert len(rep["attempts"]) > 1  # the ladder was exhausted


def _sphere(tmp_path):
    out = str(tmp_path / "s.msh")
    generate("sphere", {"radius": 1.0}, 0.1, out)
    return load_mesh(out)


def _remove(v, t, mask):
    return v, t[~mask]


def test_repair_fills_small_hole(tmp_path):
    v, t = _sphere(tmp_path)
    assert mesh_stats(v, t)["closed"]
    # drop one triangle and its neighbour sharing a vertex: a small (4-5 edge) hole
    c = v[t].mean(axis=1)
    i = int(np.argmax(c[:, 2]))
    near = np.linalg.norm(c - c[i], axis=1) < 0.07
    v2, t2 = _remove(v, t, near)
    st = mesh_stats(v2, t2)
    assert not st["closed"] and st["n_boundary_edges"] >= 3
    v3, t3, info = repair_mesh(v2, t2, 0.1)
    assert info["n_filled_holes"] >= 1 and info["n_remaining_holes"] == 0
    assert mesh_stats(v3, t3)["closed"]
    o = check_orientation(v3, t3)
    assert o["consistent"] and o["outward"] is True
    assert signed_volume(v3, t3) == pytest.approx(4 / 3 * np.pi, rel=0.05)


def test_repair_does_not_fill_large_opening(tmp_path):
    v, t = _sphere(tmp_path)
    cut = v[t].mean(axis=1)[:, 2] > 0.3  # spherical cap, circle of radius ~0.95
    v2, t2 = _remove(v, t, cut)
    v3, t3, info = repair_mesh(v2, t2, 0.1)
    assert info["n_filled_holes"] == 0 and info["n_remaining_holes"] == 1
    assert info["remaining_holes"][0]["perimeter_m"] > 5.0
    assert not mesh_stats(v3, t3)["closed"]


def test_repair_never_caps_an_open_sheet():
    # small flat square sheet: its boundary is a simple loop below the size limit but filling it
    # would just add a second sheet on top of the first
    n = 4
    xs = np.linspace(0, 0.3, n)
    X, Y = np.meshgrid(xs, xs)
    v = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    t = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            t += [(a, b, d), (a, d, c)]
    v2, t2, info = repair_mesh(v, np.asarray(t), 0.1)
    assert info["n_filled_holes"] == 0 and len(t2) == len(t)


def test_repair_welds_duplicate_vertices(tmp_path):
    v, t = _sphere(tmp_path)
    # split every vertex copy per triangle (STL-like soup)
    vs = v[t].reshape(-1, 3)
    ts = np.arange(vs.shape[0]).reshape(-1, 3)
    v3, t3, info = repair_mesh(vs, ts, 0.1)
    assert mesh_stats(v3, t3)["closed"] and v3.shape[0] == v.shape[0]


def _gapped_box(path: Path, size: float = 1000.0, gap: float = 0.05) -> Path:
    """Box (mm) of six unsewn faces; the top face is lifted by ``gap`` mm: open until sewn at >= ~0.05 mm."""
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        v = [(0, 0, 0), (size, 0, 0), (size, size, 0), (0, size, 0),
             (0, 0, size), (size, 0, size), (size, size, size), (0, size, size)]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        for k, f in enumerate(faces):
            dz = gap if k == 1 else 0.0
            pts = [occ.addPoint(v[i][0], v[i][1], v[i][2] + dz) for i in f]
            ls = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
            occ.addPlaneSurface([occ.addCurveLoop(ls)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _verdict(rep):
    return (rep["tolerance_mm"], rep["closed"], rep["n_filled_holes"], rep["n_remaining_holes"],
            rep["remaining_boundary_edges"], rep["non_manifold_edges"])


def test_coarse_probe_ladder_picks_the_same_rung_as_the_full_ladder(tmp_path):
    f = _gapped_box(tmp_path / "gap.igs")
    v, t, rep = import_cad(str(f), 0.03)                      # coarse probe ladder (default)
    v2, t2, rep2 = import_cad(str(f), 0.03, probe_divisions=1e9)   # every rung meshed at the requested edge
    assert rep["probe_edge_m"] > 0.03 * 2 and rep2["probe_edge_m"] == pytest.approx(0.03)
    assert rep["tolerance_mm"] == pytest.approx(0.0866, rel=1e-2) and rep["closed"]
    assert _verdict(rep) == _verdict(rep2)
    # the ladder judged the same rungs: plain import + 4 healing tolerances, the last one closes
    assert [a["tol_mm"] for a in rep["attempts"]] == [a["tol_mm"] for a in rep2["attempts"]]
    assert [a["closed"] for a in rep["attempts"]] == [False, False, False, False, True]
    # the final mesh is the fine one (requested edge), not the coarse probe
    assert mesh_stats(v, t)["closed"] and len(t) > 3 * rep["attempts"][-1]["n_triangles"]   # attempts: coarse mesh
    assert abs(len(t) - len(t2)) <= 0.05 * len(t2)
    assert rep["algorithm"] == cadmod.DEFAULT_ALGORITHM and rep["from_cache"] is False
    assert {"import", "heal", "mesh", "repair", "total", "threads"} <= set(rep["timings"])


def test_open_surface_verdict_is_independent_of_the_probe_size(tmp_path):
    def build(occ):
        occ.addBox(0, 0, 0, 100, 100, 100)
        occ.remove([(3, 1)], recursive=False)
        occ.remove([(2, 6)], recursive=False)
    f = _write(tmp_path / "open.igs", build)
    _, _, a = import_cad(str(f), 0.02)
    _, _, b = import_cad(str(f), 0.02, probe_divisions=1e9)
    assert _verdict(a) == _verdict(b) and not a["closed"]


def test_healed_cache_remesh_skips_the_ladder(tmp_path):
    f = _gapped_box(tmp_path / "gap.igs")
    healed = tmp_path / "cache" / "healed.brep"
    v, t, rep = import_cad(str(f), 0.3, healed_path=str(healed))
    assert healed.is_file() and healed.with_suffix(".json").is_file()
    v2, t2, rep2 = remesh_cad(str(healed), 0.05)
    assert rep2["from_cache"] is True and rep2["timings"]["heal"] == 0.0 and rep2["timings"]["import"] == 0.0
    assert rep2["tolerance_mm"] == rep["tolerance_mm"] and rep2["attempts"] == rep["attempts"]
    assert rep2["closed"] and mesh_stats(v2, t2)["closed"] and check_orientation(v2, t2)["outward"] is True
    assert len(t2) > 3 * len(t)
    # the same as importing from scratch at that size
    v3, t3, rep3 = import_cad(str(f), 0.05)
    assert _verdict(rep2) == _verdict(rep3) and abs(len(t2) - len(t3)) <= 0.05 * len(t3)
    assert _extent(v2) == pytest.approx(_extent(v3), abs=1e-6)
    assert mesh_stats(v2, t2)["max_edge_m"] == pytest.approx(mesh_stats(v3, t3)["max_edge_m"], rel=0.1)
    # scale is applied after the cache, so remeshing can rescale
    v4, _, rep4 = remesh_cad(str(healed), 0.5, scale=0.1)
    assert _extent(v4) == pytest.approx(0.1 * _extent(v2), rel=1e-6) and rep4["scale"] == 0.1
    with pytest.raises(ValueError):
        remesh_cad(str(healed), -1.0)


def test_healed_cache_of_solid_model(tmp_path):
    f = _write(tmp_path / "two.step", lambda occ: (occ.addBox(0, 0, 0, 100, 100, 100), occ.addBox(50, 0, 0, 100, 100, 100)))
    healed = tmp_path / "h.brep"
    v, t, rep = import_cad(str(f), 0.04, healed_path=str(healed))
    v2, t2, rep2 = remesh_cad(str(healed), 0.03)
    assert rep["fused_solids"] == 2 and rep2["fused_solids"] == 2   # notes survive the cache
    assert signed_volume(v2, t2) == pytest.approx(0.15 * 0.1 * 0.1, rel=1e-9) and rep2["closed"]


def test_progress_callback_reports_stages(tmp_path):
    f = _gapped_box(tmp_path / "gap.igs")
    calls = []
    import_cad(str(f), 0.03, progress=lambda stage, msg, frac, attempt=None, n_attempts=None:
               calls.append((stage, msg, frac, attempt, n_attempts)))
    stages = [c[0] for c in calls]
    assert stages[0] == "import" and stages[-1] == "stats"
    assert {"import", "heal", "mesh", "repair", "stats"} <= set(stages)
    fr = [c[2] for c in calls]
    assert fr == sorted(fr) and 0.0 <= fr[0] and fr[-1] <= 1.0          # monotone
    heal = [c for c in calls if c[0] == "heal"]
    assert all(c[4] == 6 for c in heal) and max(c[3] for c in heal) >= 5   # plain + 5 tolerances


def test_parallel_ladder_matches_the_serial_ladder(tmp_path, monkeypatch):
    f = _gapped_box(tmp_path / "gap.igs")
    monkeypatch.setattr(cadmod, "PARALLEL_MIN_BREP_BYTES", 0)
    monkeypatch.setenv("RKA_CAD_WORKERS", "1")
    _, _, serial = import_cad(str(f), 0.03)
    monkeypatch.setenv("RKA_CAD_WORKERS", "4")
    _, _, par = import_cad(str(f), 0.03)
    assert _verdict(serial) == _verdict(par)
    assert [(a["tol_mm"], a["closed"]) for a in serial["attempts"]] == [(a["tol_mm"], a["closed"]) for a in par["attempts"]]


def test_hanging_rungs_are_killed(tmp_path, monkeypatch):
    """Big models run every rung in a child process with a timeout (Gmsh's mesher can hang)."""
    f = _gapped_box(tmp_path / "gap.igs")
    monkeypatch.setattr(cadmod, "PARALLEL_MIN_BREP_BYTES", 0)
    monkeypatch.setenv("RKA_CAD_RUNG_TIMEOUT", "0.001")
    t0 = __import__("time").time()
    with pytest.raises(ValueError, match="zaman aşımı"):
        import_cad(str(f), 0.03)
    assert __import__("time").time() - t0 < 60


def test_thread_and_worker_settings(monkeypatch):
    import os
    monkeypatch.delenv("RKA_MESH_THREADS", raising=False)
    monkeypatch.delenv("RKA_THREADS", raising=False)
    monkeypatch.delenv("RKA_CAD_WORKERS", raising=False)
    assert mesh_threads() == len(os.sched_getaffinity(0))      # all usable cores by default, no hard cap
    monkeypatch.setenv("RKA_THREADS", "3")
    assert mesh_threads() == 3
    monkeypatch.setenv("RKA_MESH_THREADS", "7")
    assert mesh_threads() == 7
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(16)))
    monkeypatch.delenv("RKA_MESH_THREADS")
    monkeypatch.delenv("RKA_THREADS")
    assert mesh_threads() == 16
    monkeypatch.setattr(cadmod, "_available_memory_bytes", lambda: None)
    assert cadmod.ladder_workers(5) == 5 and cadmod.ladder_workers(20) == 16     # scales beyond 4
    monkeypatch.setattr(cadmod, "_available_memory_bytes", lambda: int(2.0e9))
    assert cadmod.ladder_workers(5) == 1                                        # memory bound
    monkeypatch.setenv("RKA_CAD_WORKERS", "3")
    assert cadmod.ladder_workers(5) == 3


@pytest.mark.parametrize("alg", [1, 5, 6])
def test_mesh_algorithms_produce_closed_meshes(tmp_path, alg):
    f = _write(tmp_path / "b.step", lambda occ: occ.addBox(0, 0, 0, 100, 60, 40))
    v, t, rep = import_cad(str(f), 0.02, algorithm=alg)
    assert rep["closed"] and rep["algorithm"] == alg and mesh_stats(v, t)["max_edge_m"] <= 0.025


@pytest.mark.slow
@pytest.mark.skipif(not AUSTIN.is_file(), reason="Austin PRIME IGES test file not available (set RKA_TEST_CAD)")
def test_austin_prime_iges(tmp_path):
    healed = tmp_path / "healed.brep"
    v, t, rep = import_cad(str(AUSTIN), 0.35, healed_path=str(healed))
    assert rep["closed"] and mesh_stats(v, t)["closed"]
    assert _extent(v) == pytest.approx([15.06, 14.80, 3.13], abs=0.02)
    assert check_orientation(v, t)["outward"] is True
    assert rep["n_remaining_holes"] == 0 and rep["seconds"] < 300
    assert rep["tolerance_mm"] == pytest.approx(1.067, rel=0.01) and len(t) == pytest.approx(12990, rel=0.02)  # = the old all-fine ladder (tol 1.067 mm, 12990 tri)
    # re-mesh from the cached healed shape at half the edge: no ladder, no import
    t0 = rep["seconds"]
    v2, t2, rep2 = remesh_cad(str(healed), 0.175)
    assert rep2["from_cache"] and rep2["timings"]["heal"] == 0.0 and rep2["tolerance_mm"] == rep["tolerance_mm"]
    assert rep2["seconds"] < max(15.0, 0.5 * t0) and len(t2) > 2 * len(t)
    # (whether the cached tolerance still closes the surface at the finer size depends on the hole-fill
    # limit; the backend worker falls back to the full ladder when it does not)
