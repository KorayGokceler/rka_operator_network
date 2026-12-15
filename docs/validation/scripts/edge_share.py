"""Edge enhancement: share of sharp-edge triangles among the strongest-current triangles vs their share of the mesh.
Usage: python edge_share.py result.h5 exc..."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
d = V.load_result(sys.argv[1]); v, t, rwg = d["v"], d["t"], d["rwg"]
area, n, c = V.tri_geom(v, t)
tp, tm = rwg["tri_plus"], rwg["tri_minus"]
sharp = np.einsum("ij,ij->i", n[tp], n[tm]) < np.cos(np.deg2rad(30))
edge = np.zeros(t.shape[0], bool); edge[tp[sharp]] = True; edge[tm[sharp]] = True
out = {"edge_share_of_mesh": float(edge.mean())}
for e in map(int, sys.argv[2:]):
    th, ph, pol, ia, ip = V.exc_angles(d, e)
    J = np.linalg.norm(V.triangle_currents(d["coef"][list(d["cidx"]).index(e)], v, t, rwg), axis=1)
    top = J >= np.percentile(J, 99)
    out[f"phi{ph:g}_{pol}"] = dict(edge_share_top1pct=float(edge[top].mean()),
                                   enrichment=float(edge[top].mean() / edge.mean()))
print(json.dumps(out, indent=1))
json.dump(out, open(f"out/edge_share_{os.path.basename(sys.argv[1]).replace('.h5','')}.json", "w"), indent=1)
