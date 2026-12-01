import json
import threading

import numpy as np
import pytest

from rka_py.geometry import (
    SHAPES,
    build_surface_mesh,
    check_orientation,
    generate,
    load_mesh,
    mesh_stats,
    orient_outward,
    signed_volume,
    triangle_areas,
    triangle_normals,
)

# coarse mesh edge length for every shape
H = {
    "sphere": 0.25, "plate": 0.12, "cube": 0.2, "cylinder": 0.15,
    "ogive": 0.012, "double_ogive": 0.012, "almond": 0.012, "cone_sphere": 0.02,
}
CLOSED = [s for s in H if s != "plate"]


def test_shapes_catalogue_format():
    assert [s["shape"] for s in SHAPES] == [
        "sphere", "plate", "cube", "cylinder", "ogive", "double_ogive", "almond", "cone_sphere"
    ]
    labels = {s["shape"]: s["label"] for s in SHAPES}
    assert labels["sphere"] == "Küre" and labels["plate"] == "Kare plaka" and labels["cube"] == "Küp"
    assert labels["cylinder"] == "Silindir" and labels["almond"] == "NASA badem"
    assert labels["double_ogive"] == "Çift ogive" and labels["cone_sphere"] == "Koni-küre"
    for s in SHAPES:
        assert set(s) == {"shape", "label", "params"}
        assert s["params"]
        for p in s["params"]:
            assert set(p) == {"name", "label", "unit", "default", "min"}
            assert p["default"] > p["min"]
    json.dumps(SHAPES)  # JSON serializable (served by the REST API)


@pytest.mark.parametrize("shape", list(H))
def test_generate_every_shape(shape, tmp_path):
    h = H[shape]
    out = tmp_path / f"{shape}.msh"
    generate(shape, {}, h, str(out))
    txt = out.read_text()
    assert txt.startswith("$MeshFormat\n4.1 0 8")
    v, t = load_mesh(str(out))
    assert v.dtype == np.float64 and t.dtype == np.int32 and v.shape[1] == 3 and t.shape[1] == 3
    st = mesh_stats(v, t)
    assert st["n_triangles"] > 20
    assert st["non_manifold_edges"] == 0
    assert 0.5 * h < st["mean_edge_m"] < 1.25 * h
    assert st["max_edge_m"] < 2.0 * h
    ori = check_orientation(v, t)
    assert ori["consistent"]
    if shape == "plate":
        assert not st["closed"] and st["n_boundary_edges"] > 0
        n = triangle_normals(v, t)
        assert np.all(n[:, 2] > 0.999)
        assert np.sum(triangle_areas(v, t)) == pytest.approx(1.0, rel=1e-9)
        assert np.allclose(v[:, 2], 0.0)
    else:
        assert st["closed"] and st["n_boundary_edges"] == 0
        assert ori["outward"] is True and ori["signed_volume"] > 0
        # N ~ 1.5 * n_triangles for closed surfaces (exact for closed manifolds: 3Nt = 2 Ne)
        assert st["n_edges"] == pytest.approx(1.5 * st["n_triangles"], rel=1e-12)
        assert v.shape[0] - st["n_edges"] + st["n_triangles"] == 2  # Euler characteristic


def _check_normals_outward(v, t, center=None):
    n = triangle_normals(v, t)
    c = v[t].mean(axis=1)
    c = c - (np.zeros(3) if center is None else center)
    return np.mean(np.einsum("ij,ij->i", n, c / np.linalg.norm(c, axis=1, keepdims=True)))


def test_volumes_and_extents():
    v, t = build_surface_mesh("sphere", {"radius": 2.0}, 0.2)
    assert signed_volume(v, t) == pytest.approx(4 / 3 * np.pi * 8, rel=0.01)
    assert _check_normals_outward(v, t) > 0.99
    assert np.max(np.linalg.norm(v, axis=1)) == pytest.approx(2.0, rel=1e-9)

    v, t = build_surface_mesh("cube", {"side": 2.0}, 0.4)
    assert signed_volume(v, t) == pytest.approx(8.0, rel=1e-9)
    st = mesh_stats(v, t)
    assert st["bbox_min"] == pytest.approx([-1, -1, -1]) and st["bbox_max"] == pytest.approx([1, 1, 1])

    v, t = build_surface_mesh("cylinder", {"radius": 0.5, "height": 2.0}, 0.1)
    assert signed_volume(v, t) == pytest.approx(np.pi * 0.25 * 2.0, rel=0.02)

    # EMCC ogive: 10 in long, 1 in radius, volume of a lens of revolution
    v, t = build_surface_mesh("ogive", {}, 0.004)
    st = mesh_stats(v, t)
    assert st["bbox_max"][0] - st["bbox_min"][0] == pytest.approx(0.254, rel=1e-6)
    assert st["bbox_max"][1] == pytest.approx(0.0254, rel=2e-3)
    c, a = 0.127, 0.0254
    big_r = (c * c + a * a) / (2 * a)
    xs = np.linspace(-c, c, 20001)
    rr = np.sqrt(big_r**2 - xs**2) - (big_r - a)
    vol = np.pi * np.trapezoid(rr**2, xs)
    assert signed_volume(v, t) == pytest.approx(vol, rel=0.01)

    # almond: length 9.936 in, flat in z
    v, t = build_surface_mesh("almond", {}, 0.004)
    st = mesh_stats(v, t)
    assert st["bbox_max"][0] - st["bbox_min"][0] == pytest.approx(0.252374, rel=1e-3)
    ext = np.array(st["bbox_max"]) - np.array(st["bbox_min"])
    assert ext[2] / ext[1] == pytest.approx(0.193333, rel=0.02)
    # sharp tip toward +x: the cross-section radius vanishes there
    assert np.ptp(v[v[:, 0] > st["bbox_max"][0] - 1e-9][:, 1]) < 1e-6

    v, t = build_surface_mesh("cone_sphere", {"sphere_radius": 0.05, "cone_half_angle_deg": 10.0}, 0.01)
    st = mesh_stats(v, t)
    total = 0.05 * (1 + 1 / np.sin(np.radians(10)))
    assert st["bbox_max"][0] - st["bbox_min"][0] == pytest.approx(total, rel=1e-3)
    assert st["bbox_max"][1] == pytest.approx(0.05, rel=1e-2)  # ring sampling may miss the equator


def test_orient_outward_repairs_flipped_meshes():
    for shape in ("cube", "ogive"):
        v, t = build_surface_mesh(shape, {}, H[shape])
        rng = np.random.default_rng(0)
        bad = t.copy()
        flip = rng.random(t.shape[0]) < 0.5
        bad[flip] = bad[flip][:, [0, 2, 1]]
        assert not check_orientation(v, bad)["consistent"]
        fixed = orient_outward(v, bad)
        ori = check_orientation(v, fixed)
        assert ori["consistent"] and ori["outward"] is True
        # fully inverted mesh is flipped back as well
        inv = t[:, [0, 2, 1]]
        assert check_orientation(v, orient_outward(v, inv))["outward"] is True


def test_invalid_input(tmp_path):
    with pytest.raises(ValueError):
        generate("teapot", {}, 0.1, str(tmp_path / "x.msh"))
    with pytest.raises(ValueError):
        generate("sphere", {"radius": -1.0}, 0.1, str(tmp_path / "x.msh"))
    with pytest.raises(ValueError):
        generate("sphere", {"radius": 1.0, "bogus": 2.0}, 0.1, str(tmp_path / "x.msh"))
    with pytest.raises(ValueError):
        generate("sphere", {}, 0.0, str(tmp_path / "x.msh"))


def test_repeated_and_threaded_generation(tmp_path):
    errors = []

    def work(i):
        try:
            generate("cube", {"side": 1.0 + 0.1 * i}, 0.3, str(tmp_path / f"c{i}.msh"))
            generate("plate", {}, 0.3, str(tmp_path / f"p{i}.msh"))
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    generate("cube", {}, 0.3, str(tmp_path / "main.msh"))
    threads = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    generate("cylinder", {}, 0.3, str(tmp_path / "after.msh"))  # still usable after threads
    for i in range(3):
        v, t = load_mesh(str(tmp_path / f"c{i}.msh"))
        assert mesh_stats(v, t)["closed"]


@pytest.mark.parametrize("shape", list(H))
@pytest.mark.parametrize("frac", [0.5, 0.25, 0.1])
def test_max_edge_close_to_requested(shape, frac):
    """The longest edge stays within 1.3x the requested edge length, also for coarse meshes."""
    size = {"sphere": 1.0, "plate": 1.0, "cube": 1.0, "cylinder": 1.0,
            "ogive": 0.254, "double_ogive": 0.254, "almond": 0.252, "cone_sphere": 0.53}[shape]
    h = frac * size
    v, t = build_surface_mesh(shape, {}, h)
    assert mesh_stats(v, t)["max_edge_m"] <= 1.3 * h


def test_max_edge_reported_backend_case():
    h = 0.125
    v, t = build_surface_mesh("sphere", {"radius": 0.3}, h)
    assert mesh_stats(v, t)["max_edge_m"] <= 1.3 * h
    v, t = build_surface_mesh("sphere", {"radius": 0.5}, 0.05)
    assert mesh_stats(v, t)["max_edge_m"] <= 1.3 * 0.05
