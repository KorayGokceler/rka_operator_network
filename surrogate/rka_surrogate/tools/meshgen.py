"""Tiny dependency-free surface mesh generators + OBJ writer (tests, synthetic shards)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def icosphere(radius: float = 1.0, subdivisions: int = 2, stretch=(1.0, 1.0, 1.0)):
    """Outward-oriented icosphere (20 * 4^s triangles), optionally stretched into an ellipsoid."""
    t = (1.0 + 5 ** 0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(subdivisions):
        verts = list(v)
        cache: dict = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        nf = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(nf)
    v = v * radius * np.asarray(stretch, dtype=float)[None, :]
    return v, f.astype(np.int32)


def plate(lx: float, ly: float, nx: int, ny: int):
    """Flat plate in z = 0 (normals +z), nx x ny cells, 2 triangles per cell."""
    xs, ys = np.linspace(-lx / 2, lx / 2, nx + 1), np.linspace(-ly / 2, ly / 2, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    v = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    f = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return v, f.astype(np.int32)


def write_obj(path, vertices: np.ndarray, triangles: np.ndarray) -> Path:
    path = Path(path)
    with open(path, "w") as fh:
        for p in vertices:
            fh.write(f"v {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n")
        for t in triangles:
            fh.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    return path


def uv_sphere(n_unknowns: int, radius: float = 1.0):
    """Closed, outward-oriented UV-sphere with ~n_unknowns RWG unknowns (N = 1.5 Nt, Nt = 2 n_lon (n_lat - 1));
    any size (benchmarks). Poles are fan triangles; the mesh is only meant for timing / memory tests."""
    nt = max(8, int(round(2.0 * n_unknowns / 3.0)))
    n_lat = max(3, int(round(np.sqrt(nt / 2.0))) + 1)
    n_lon = max(3, int(round(nt / (2.0 * (n_lat - 1)))))
    th = np.linspace(0.0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0.0, 2 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    ring = np.column_stack([np.sin(T).ravel() * np.cos(P).ravel(), np.sin(T).ravel() * np.sin(P).ravel(), np.cos(T).ravel()])
    v = np.vstack([[0, 0, 1.0], ring, [0, 0, -1.0]]) * radius
    ids = (1 + np.arange((n_lat - 1) * n_lon)).reshape(n_lat - 1, n_lon)
    nxt = np.roll(ids, -1, axis=1)
    tris = [np.column_stack([np.zeros(n_lon, int), ids[0], nxt[0]])]
    a, b, c, d = ids[:-1].ravel(), nxt[:-1].ravel(), ids[1:].ravel(), nxt[1:].ravel()
    tris += [np.column_stack([a, c, b]), np.column_stack([b, c, d])]
    south = v.shape[0] - 1
    tris.append(np.column_stack([np.full(n_lon, south), nxt[-1], ids[-1]]))
    return v, np.concatenate(tris).astype(np.int32)
