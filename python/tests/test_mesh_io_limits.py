"""Mesh files with numbers that do not fit their content must fail cheaply; normal files read as before."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from rka_py.geometry.mesh_io import load_mesh, write_msh

V = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
T = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def _msh22(tags, tris) -> str:
    nodes = "".join(f"{t} {x:g} {y:g} {z:g}\n" for t, (x, y, z) in zip(tags, V))
    elems = "".join(f"{i + 1} 2 2 0 1 {a} {b} {c}\n" for i, (a, b, c) in enumerate(tris))
    return (f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(tags)}\n{nodes}$EndNodes\n"
            f"$Elements\n{len(tris)}\n{elems}$EndElements\n")


@pytest.mark.parametrize("tags", [[1, 2, 3, 4], [40, 7, 1000, 3], [1, 2, 9_000_000_000, 4]])
def test_any_node_numbers(tmp_path, tags):
    f = tmp_path / "a.msh"
    f.write_text(_msh22(tags, np.asarray(tags)[T].tolist()))
    tracemalloc.start()
    v, t = load_mesh(str(f))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.array_equal(v, V) and np.array_equal(t, T) and peak < 200e6


@pytest.mark.parametrize("elems", [[[1, 2, 5]], [[1, 2, 9_000_000_000]], [[0, 1, 2]], [[-1, 2, 3]]])
def test_unknown_node_is_an_error(tmp_path, elems):
    f = tmp_path / "a.msh"
    f.write_text(_msh22([1, 2, 3, 4], elems))
    with pytest.raises(ValueError):
        load_mesh(str(f))


def test_counts_that_do_not_fit_the_file(tmp_path):
    f = tmp_path / "a.msh"
    write_msh(str(f), V, T)
    good = f.read_text()
    for old, new in (("$Nodes\n1 4 1 4\n", "$Nodes\n900000000000 4 1 4\n"), ("2 1 0 4\n", "2 1 0 900000000000\n"),
                     ("$Elements\n1 4 1 4\n2 1 2 4\n", "$Elements\n1 4 1 4\n2 1 2 900000000000\n"),
                     ("2 1 0 4\n", "2 1 0 -4\n")):
        assert old in good
        f.write_text(good.replace(old, new))
        with pytest.raises(ValueError):
            load_mesh(str(f))
    f.write_text(good)
    v, t = load_mesh(str(f))
    assert np.array_equal(v, V) and np.array_equal(t, T)
    f.write_text(_msh22([1, -2, 3, 4], [[1, 3, 4]]))
    with pytest.raises(ValueError):
        load_mesh(str(f))


@pytest.mark.parametrize("face", ["f 1 2 9000000000", "f 1 2 -9", "f 0 1 2"])
def test_obj_face_outside_the_vertices(tmp_path, face):
    f = tmp_path / "a.obj"
    f.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n" + face + "\n")
    with pytest.raises(ValueError):
        load_mesh(str(f))
