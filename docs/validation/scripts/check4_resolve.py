"""Check 4: independent re-solve with tighter settings vs the stored (production-setting) solution.
Usage: python check4_resolve.py stored.h5 reference.h5"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
a, b = V.load_result(sys.argv[1]), V.load_result(sys.argv[2])
assert np.allclose(a["v"], b["v"]) and (a["t"] == b["t"]).all() and all((a["rwg"][k] == b["rwg"][k]).all() for k in a["rwg"])
rows = []
for ib, ph in enumerate(b["phi"]):
    ia = int(np.where(np.isclose(a["phi"], ph))[0][0])
    for ip, pol in enumerate(b["pols"]):
        ea, eb = ia * len(a["pols"]) + ip, ib * len(b["pols"]) + ip
        Ia = a["coef"][list(a["cidx"]).index(ea)]; Ib = b["coef"][list(b["cidx"]).index(eb)]
        rel = np.linalg.norm(Ia - Ib) / np.linalg.norm(Ib)
        sa, sb = a["sigma"][ia, ip], b["sigma"][ib, ip]
        rows.append(dict(phi=float(ph), pol=pol, coef_rel_l2=float(rel),
                         copol_stored_dbsm=float(V.db(sa[ip])), copol_ref_dbsm=float(V.db(sb[ip])),
                         copol_diff_db=float(V.db(sa[ip]) - V.db(sb[ip])),
                         xpol_stored_dbsm=float(V.db(sa[1 - ip])), xpol_ref_dbsm=float(V.db(sb[1 - ip])),
                         F_rel=float(np.linalg.norm(a["F"][ia, ip] - b["F"][ib, ip]) / np.linalg.norm(b["F"][ib, ip])),
                         iters_stored=int(a["iters"][ea]), iters_ref=int(b["iters"][eb]),
                         res_ref=float(b["final_res"][eb])))
        print(json.dumps(rows[-1]))
summary = dict(max_abs_copol_db=max(abs(r["copol_diff_db"]) for r in rows),
               median_abs_copol_db=float(np.median([abs(r["copol_diff_db"]) for r in rows])),
               max_coef_rel=max(r["coef_rel_l2"] for r in rows), median_coef_rel=float(np.median([r["coef_rel_l2"] for r in rows])),
               ref_config=dict(solver=b["config"]["solver"], mlfma=b["config"]["mlfma"]),
               ref_solve_seconds=float(b["meta"]["solve_seconds"]), ref_total_seconds=float(b["meta"]["total_seconds"]))
print(json.dumps(summary, indent=1))
json.dump(dict(rows=rows, summary=summary), open("out/check4_resolve.json", "w"), indent=1)
