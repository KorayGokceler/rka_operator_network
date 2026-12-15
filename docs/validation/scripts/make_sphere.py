"""Icosphere of radius R (vertices on the sphere), `level` midpoint subdivisions, written as .obj.
Usage: python make_sphere.py R level out.obj"""
import sys
import numpy as np
R, level, out = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
p = (1 + 5 ** 0.5) / 2
V = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p),
     (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
     (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
     (9, 8, 1)]
V = [np.array(v, float) / np.linalg.norm(v) for v in V]
for _ in range(level):
    cache, F2 = {}, []
    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            m = V[a] + V[b]; V.append(m / np.linalg.norm(m)); cache[key] = len(V) - 1
        return cache[key]
    for a, b, c in F:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    F = F2
V = np.array(V) * R
e = np.linalg.norm(V[np.array(F)[:, 0]] - V[np.array(F)[:, 1]], axis=1)
print(f"verts {len(V)} tris {len(F)} N {len(F)*3//2} edge mean {e.mean()*1e3:.2f} mm max {e.max()*1e3:.2f} mm")
with open(out, "w") as fh:
    for v in V:
        fh.write(f"v {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}\n")
    for f in F:
        fh.write(f"f {f[0]+1} {f[1]+1} {f[2]+1}\n")
