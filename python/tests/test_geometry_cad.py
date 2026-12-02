"""CAD (STEP / IGES) import: units, healing, solid fusion, mesh-level hole repair."""
import json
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
    repair_mesh,
    signed_volume,
)

PYTHON_DIR = str(Path(__file__).resolve().parents[1])
AUSTIN = Path("/tmp/claude-0/-home-user-rka-operator-network/c47570cc-716b-5ff4-ae7b-2bda5f4c0316/"
              "scratchpad/cad/Closed-Duct_PRIME_model_s7.igs")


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


@pytest.mark.slow
@pytest.mark.skipif(not AUSTIN.is_file(), reason="Austin PRIME IGES test file not available")
def test_austin_prime_iges():
    v, t, rep = import_cad(str(AUSTIN), 0.35)
    assert rep["closed"] and mesh_stats(v, t)["closed"]
    assert _extent(v) == pytest.approx([15.06, 14.80, 3.13], abs=0.02)
    assert check_orientation(v, t)["outward"] is True
    assert rep["n_remaining_holes"] == 0 and rep["seconds"] < 300
