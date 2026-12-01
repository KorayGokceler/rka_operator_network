import numpy as np
import pytest

from rka_py.geometry import (
    build_surface_mesh,
    load_mesh,
    mesh_stats,
    write_msh,
    write_obj,
    write_stl,
)
from rka_py.geometry.shapes import _GMSH_LOCK, icosphere


def canon(v, t):
    """Orientation-preserving canonical form: sorted (rounded) vertex triples per triangle."""
    tri = np.round(v[t], 9)
    key = sorted(tuple(map(tuple, np.sort(tr.reshape(3, 3), axis=0).tolist())) for tr in tri)
    return key


@pytest.fixture(scope="module")
def mesh():
    return build_surface_mesh("cube", {"side": 1.0}, 0.25)


def same_geometry(m1, m2):
    v1, t1 = m1
    v2, t2 = m2
    assert v1.shape == v2.shape and t1.shape == t2.shape
    s1, s2 = mesh_stats(v1, t1), mesh_stats(v2, t2)
    for k in ("n_edges", "n_boundary_edges", "closed", "non_manifold_edges"):
        assert s1[k] == s2[k]
    np.testing.assert_allclose(s1["bbox_min"], s2["bbox_min"], atol=1e-6)
    np.testing.assert_allclose(s1["bbox_max"], s2["bbox_max"], atol=1e-6)
    assert canon(v1, t1) == canon(v2, t2) or np.allclose(
        np.sort(np.linalg.norm(v1, axis=1)), np.sort(np.linalg.norm(v2, axis=1)), atol=1e-6
    )


def test_msh_roundtrip_exact(mesh, tmp_path):
    v, t = mesh
    p = tmp_path / "m.msh"
    write_msh(str(p), v, t)
    v2, t2 = load_mesh(str(p))
    np.testing.assert_array_equal(t2, t)
    np.testing.assert_allclose(v2, v, rtol=0, atol=1e-15)
    v3, t3 = load_mesh(str(p), scale=0.001)
    np.testing.assert_allclose(v3, v * 0.001)


@pytest.mark.parametrize("version", ["4.1", "2.2"])
def test_gmsh_written_msh(version, tmp_path):
    """Our parser reads files written by gmsh itself (v2.2 and v4.1 ASCII, with extra entities)."""
    import gmsh

    p = tmp_path / f"g{version}.msh"
    with _GMSH_LOCK:
        gmsh.initialize([], readConfigFiles=False, run=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("b")
            gmsh.model.occ.addBox(0, 0, 0, 1, 2, 3)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.8)
            gmsh.option.setNumber("Mesh.MshFileVersion", float(version))
            gmsh.option.setNumber("Mesh.Binary", 0)
            gmsh.model.mesh.generate(3)  # volume mesh: tets/lines/points must be ignored
            gmsh.write(str(p))
        finally:
            gmsh.finalize()
    v, t = load_mesh(str(p))
    st = mesh_stats(v, t)
    assert st["closed"] and st["non_manifold_edges"] == 0
    assert st["bbox_min"] == pytest.approx([0, 0, 0]) and st["bbox_max"] == pytest.approx([1, 2, 3])
    assert v.shape[0] == st["n_vertices"]  # unreferenced (volume) nodes dropped


def test_msh_binary_rejected(tmp_path):
    p = tmp_path / "b.msh"
    p.write_bytes(b"$MeshFormat\n4.1 1 8\n$EndMeshFormat\n")
    with pytest.raises(ValueError):
        load_mesh(str(p))


@pytest.mark.parametrize("binary", [True, False])
def test_stl_roundtrip_with_welding(mesh, tmp_path, binary):
    v, t = mesh
    p = tmp_path / "m.stl"
    write_stl(str(p), v, t, binary=binary)
    v2, t2 = load_mesh(str(p))
    st = mesh_stats(v2, t2)
    assert st["n_vertices"] == v.shape[0] and st["n_triangles"] == t.shape[0]
    assert st["closed"] and st["n_edges"] == mesh_stats(v, t)["n_edges"]
    np.testing.assert_allclose(np.array(st["bbox_max"]), 0.5, atol=1e-6)
    v3, _ = load_mesh(str(p), scale=1000.0)
    assert v3.max() == pytest.approx(500.0, rel=1e-6)


def test_obj_roundtrip_and_polygons(mesh, tmp_path):
    v, t = mesh
    p = tmp_path / "m.obj"
    write_obj(str(p), v, t)
    v2, t2 = load_mesh(str(p))
    assert (v2.shape, t2.shape) == (v.shape, t.shape)
    np.testing.assert_array_equal(t2, t)
    # quads, v/vt/vn indices and negative indices
    q = tmp_path / "q.obj"
    q.write_text(
        "# cube as quads\n"
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
        "vt 0 0\nvn 0 0 1\n"
        "f 4/1/1 3/1/1 2/1/1 1/1/1\nf 5//1 6//1 7//1 8//1\n"
        "f 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf -8 -4 -1 -5\n"
    )
    vq, tq = load_mesh(str(q))
    sq = mesh_stats(vq, tq)
    assert sq["n_triangles"] == 12 and sq["closed"] and sq["n_vertices"] == 8


def test_stl_duplicate_vertices_are_welded(tmp_path):
    v, t = icosphere(1.0, 3)
    p = tmp_path / "s.stl"
    write_stl(str(p), v, t)
    # file has 3 vertices per facet; after loading they must be shared again
    v2, t2 = load_mesh(str(p))
    assert v2.shape[0] == v.shape[0] and mesh_stats(v2, t2)["closed"]


def test_unsupported_extension(tmp_path):
    p = tmp_path / "x.ply"
    p.write_text("x")
    with pytest.raises(ValueError):
        load_mesh(str(p))
