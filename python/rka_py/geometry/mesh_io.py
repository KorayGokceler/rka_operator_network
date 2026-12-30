"""Mesh readers / writers: Gmsh .msh (v2.2 and v4.x ASCII), STL (ASCII/binary), OBJ.

Only surface triangles are read.  All readers return ``(vertices (Nv,3) float64,
triangles (Nt,3) int32)`` with 0-based indices and unreferenced vertices removed.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

__all__ = [
    "load_mesh",
    "write_msh",
    "write_stl",
    "write_obj",
    "weld_vertices",
    "compact_mesh",
]


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def compact_mesh(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop degenerate triangles (repeated vertex index) and unreferenced vertices."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    t = t[ok]
    used = np.zeros(v.shape[0], dtype=bool)
    used[t.ravel()] = True
    remap = np.cumsum(used) - 1
    return np.ascontiguousarray(v[used]), remap[t].astype(np.int32)


def weld_vertices(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge exactly coincident vertices (STL/OBJ meshes often duplicate vertices per face)."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    # group identical rows (stable lexsort), then number the groups by first occurrence so that
    # an already clean mesh keeps its vertex order
    order = np.lexsort((v[:, 2], v[:, 1], v[:, 0]))
    vs = v[order]
    new_group = np.ones(vs.shape[0], dtype=bool)
    new_group[1:] = np.any(vs[1:] != vs[:-1], axis=1)
    gid_sorted = np.cumsum(new_group) - 1
    first_idx = order[new_group]  # smallest original index of every group (stable sort)
    rank = np.empty(first_idx.size, dtype=np.int64)
    rank[np.argsort(first_idx, kind="stable")] = np.arange(first_idx.size)
    inv = np.empty(v.shape[0], dtype=np.int64)
    inv[order] = rank[gid_sorted]
    return v[np.sort(first_idx)], inv[t]


def _finish(v: np.ndarray, t: np.ndarray, scale: float, weld: bool) -> tuple[np.ndarray, np.ndarray]:
    if weld:
        v, t = weld_vertices(v, t)
    v, t = compact_mesh(v, t)
    if scale != 1.0:
        v = v * float(scale)
    if t.shape[0] == 0:
        raise ValueError("mesh contains no triangles")
    return v, t.astype(np.int32)


# ---------------------------------------------------------------------------------------
# Gmsh .msh
# ---------------------------------------------------------------------------------------
_SECTION = re.compile(rb"\$(\w+)\s*\n(.*?)\n\s*\$End\1", re.S)


def _read_msh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    sections = {m.group(1).decode(): m.group(2) for m in _SECTION.finditer(data)}
    if "MeshFormat" not in sections:
        raise ValueError(f"{path.name}: not a Gmsh .msh file (no $MeshFormat)")
    fmt = sections["MeshFormat"].split(b"\n", 1)[0].split()
    version = float(fmt[0])
    file_type = int(fmt[1])
    if file_type != 0:
        raise ValueError(f"{path.name}: binary .msh is not supported, save as ASCII")
    if "Nodes" not in sections or "Elements" not in sections:
        raise ValueError(f"{path.name}: missing $Nodes or $Elements")
    nodes_txt, elems_txt = sections["Nodes"], sections["Elements"]

    bad = ValueError(f"{path.name}: the counts in the file do not match its content")
    if version < 3.0:  # v2.x
        head, _, rest = nodes_txt.partition(b"\n")
        n = int(head)
        arr = np.fromstring(rest, sep=" ")
        if n < 0 or arr.size != 4 * n:
            raise bad
        arr = arr.reshape(n, 4)
        tags = arr[:, 0].astype(np.int64)
        xyz = arr[:, 1:4]
        head, _, rest = elems_txt.partition(b"\n")
        ne = int(head)
        if ne < 0:
            raise bad
        tris = []
        for line in rest.split(b"\n")[:ne]:
            p = line.split()
            if len(p) >= 4 and p[1] == b"2":  # element type 2 = 3-node triangle
                ntag = int(p[2])
                tris.append([int(x) for x in p[3 + ntag : 6 + ntag]])
        tri_tags = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    else:  # v4.0 / v4.1
        nd = np.fromstring(nodes_txt, sep=" ")
        if nd.size < 4 or not 0 <= nd[0] <= nd.size // 4:
            raise bad
        n_blocks = int(nd[0])
        pos = 4
        tag_list, xyz_list = [], []
        for _ in range(n_blocks):
            if pos + 4 > nd.size:
                raise bad
            param, nn = int(nd[pos + 2]), int(nd[pos + 3])
            pos += 4
            if param:
                raise ValueError("parametric nodes are not supported")
            if not 0 <= nn <= (nd.size - pos) // 4:
                raise bad
            if version >= 4.05:  # 4.1: tags first, then coordinates
                tg = nd[pos : pos + nn]
                co = nd[pos + nn : pos + 4 * nn].reshape(nn, 3)
                pos += 4 * nn
            else:  # 4.0: "tag x y z" rows
                rows = nd[pos : pos + 4 * nn].reshape(nn, 4)
                pos += 4 * nn
                tg, co = rows[:, 0], rows[:, 1:4]
            tag_list.append(tg)
            xyz_list.append(co)
        tags = np.concatenate(tag_list).astype(np.int64)
        xyz = np.concatenate(xyz_list)

        ed = np.fromstring(elems_txt, sep=" ")
        if ed.size < 4 or not 0 <= ed[0] <= ed.size // 4:
            raise bad
        n_blocks = int(ed[0])
        pos = 4
        tri_list = []
        for _ in range(n_blocks):
            # 4.1: dim tag type n ; 4.0: tag dim type n  (type/n are at the same offsets)
            if pos + 4 > ed.size:
                raise bad
            etype, ne = int(ed[pos + 2]), int(ed[pos + 3])
            pos += 4
            # number of node entries per element by type
            npe = {1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 6: 6, 7: 5, 8: 3, 9: 6, 15: 1}.get(etype)
            if npe is None:
                raise ValueError(f"unsupported element type {etype}")
            if not 0 <= ne <= (ed.size - pos) // (npe + 1):
                raise bad
            rows = ed[pos : pos + ne * (npe + 1)].reshape(ne, npe + 1)
            pos += ne * (npe + 1)
            if etype == 2:
                tri_list.append(rows[:, 1:4].astype(np.int64))
        tri_tags = np.concatenate(tri_list) if tri_list else np.zeros((0, 3), dtype=np.int64)

    # map node tags -> contiguous indices.  A search in the sorted tags: a table indexed by tag would take its size
    # from a number in the file
    if tags.size == 0 or tags.min() < 0:
        raise ValueError(f"{path.name}: no nodes, or a negative node tag")
    order = np.argsort(tags, kind="stable")
    ordered = tags[order]
    pos_of = np.searchsorted(ordered, tri_tags, side="right") - 1      # a repeated tag: its last node
    if tri_tags.size and (pos_of.min() < 0 or np.any(ordered[pos_of] != tri_tags)):
        raise ValueError(f"{path.name}: element references an unknown node")
    return xyz, order[pos_of]


# ---------------------------------------------------------------------------------------
# STL
# ---------------------------------------------------------------------------------------
_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)")


def _read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    if len(data) >= 84:
        n = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
        if 84 + 50 * n == len(data):  # binary STL
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            rec = np.frombuffer(data, dtype=dt, count=n, offset=84)
            v = rec["v"].reshape(-1, 3).astype(np.float64)
            return v, np.arange(v.shape[0], dtype=np.int64).reshape(-1, 3)
    vals = _VERTEX.findall(data)
    if not vals:
        raise ValueError(f"{path.name}: no STL facets found")
    v = np.array(vals, dtype=np.float64)
    if v.shape[0] % 3:
        raise ValueError(f"{path.name}: malformed ASCII STL")
    return v, np.arange(v.shape[0], dtype=np.int64).reshape(-1, 3)


# ---------------------------------------------------------------------------------------
# OBJ
# ---------------------------------------------------------------------------------------
def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts.append([float(p[1]), float(p[2]), float(p[3])])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):  # fan triangulation of polygons
                    tris.append([idx[0], idx[k], idx[k + 1]])
    if not tris:
        raise ValueError(f"{path.name}: no faces found")
    if min(map(min, tris)) < 0 or max(map(max, tris)) >= len(verts):
        raise ValueError(f"{path.name}: a face refers to a vertex that is not in the file")
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


# ---------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------
def load_mesh(path: str, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Read a surface mesh (.msh v2.2 / v4.x ASCII, .stl ASCII/binary, .obj).

    Coordinates are multiplied by ``scale``.  STL and OBJ meshes have coincident vertices welded.
    Returns ``(vertices (Nv, 3) float64, triangles (Nt, 3) int32)``.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".msh":
        v, t = _read_msh(p)
        return _finish(v, t, scale, weld=False)
    if ext == ".stl":
        v, t = _read_stl(p)
        return _finish(v, t, scale, weld=True)
    if ext == ".obj":
        v, t = _read_obj(p)
        return _finish(v, t, scale, weld=True)
    raise ValueError(f"unsupported mesh format '{ext}' (use .msh, .stl or .obj)")


def write_msh(path: str, vertices: np.ndarray, triangles: np.ndarray, name: str = "surface") -> None:
    """Write a triangle surface as Gmsh MSH v4.1 ASCII (one surface entity, physical group 1)."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3) + 1
    nv, nt = v.shape[0], t.shape[0]
    lo, hi = v.min(axis=0), v.max(axis=0)
    with open(path, "w") as fh:
        fh.write("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n")
        fh.write(f'$PhysicalNames\n1\n2 1 "{name}"\n$EndPhysicalNames\n')
        fh.write("$Entities\n0 0 1 0\n")
        fh.write(
            "1 " + " ".join(f"{x:.16g}" for x in (*lo, *hi)) + " 1 1 0\n$EndEntities\n"
        )
        fh.write(f"$Nodes\n1 {nv} 1 {nv}\n2 1 0 {nv}\n")
        np.savetxt(fh, np.arange(1, nv + 1), fmt="%d")
        np.savetxt(fh, v, fmt="%.16g")
        fh.write("$EndNodes\n")
        fh.write(f"$Elements\n1 {nt} 1 {nt}\n2 1 2 {nt}\n")
        np.savetxt(fh, np.column_stack([np.arange(1, nt + 1), t]), fmt="%d")
        fh.write("$EndElements\n")


def write_stl(path: str, vertices: np.ndarray, triangles: np.ndarray, binary: bool = True) -> None:
    """Write STL (binary by default; ASCII with ``binary=False``)."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    p = v[t]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(ln > 0, ln, 1.0)
    if binary:
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec = np.zeros(t.shape[0], dtype=dt)
        rec["n"], rec["v"] = n, p
        with open(path, "wb") as fh:
            fh.write(b"rka_py binary STL".ljust(80, b" "))
            fh.write(np.uint32(t.shape[0]).tobytes())
            fh.write(rec.tobytes())
    else:
        with open(path, "w") as fh:
            fh.write("solid rka\n")
            for ni, pi in zip(n, p):
                fh.write(f"facet normal {ni[0]:.9g} {ni[1]:.9g} {ni[2]:.9g}\n outer loop\n")
                for q in pi:
                    fh.write(f"  vertex {q[0]:.17g} {q[1]:.17g} {q[2]:.17g}\n")
                fh.write(" endloop\nendfacet\n")
            fh.write("endsolid rka\n")


def write_obj(path: str, vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Write Wavefront OBJ."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3) + 1
    with open(path, "w") as fh:
        np.savetxt(fh, v, fmt="v %.17g %.17g %.17g")
        np.savetxt(fh, t, fmt="f %d %d %d")
