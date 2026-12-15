"""Check 1 (result files): recompute monostatic F / sigma from the stored RWG coefficients and compare with the
stored values. Usage: python check1_result.py result.h5 [...]"""
import sys, time, json
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import vlib as V

out = {}
for path in sys.argv[1:]:
    d = V.load_result(path)
    k = 2 * np.pi * d["freq"] / V.C0
    E = d["cidx"]
    th, ph, ia, ip = [], [], [], []
    for e in E:
        a, b, _, i, j = V.exc_angles(d, e); th.append(a); ph.append(b); ia.append(i); ip.append(j)
    ia, ip = np.array(ia), np.array(ip)
    rows = {}
    for q in ("q1", "q7", "s3"):
        t0 = time.time()
        F = V.far_field_mono(d["v"], d["t"], d["rwg"], d["coef"], k, th, ph, quad=q)
        Fs = d["F"][ia, ip, :]
        sig = 4 * np.pi * np.abs(F) ** 2
        ss = d["sigma"][ia, ip, :]
        co = np.array([sig[n, ip[n]] for n in range(len(E))]); co_s = np.array([ss[n, ip[n]] for n in range(len(E))])
        dco = np.abs(V.db(co) - V.db(co_s))
        relF = np.linalg.norm(F - Fs, axis=1) / np.linalg.norm(Fs, axis=1)
        # sigma stored vs 4 pi |F stored|^2
        selfc = np.max(np.abs(V.db(ss) - V.db(4 * np.pi * np.abs(Fs) ** 2)))
        rows[q] = dict(max_db_copol=float(dco.max()), median_db_copol=float(np.median(dco)),
                       max_relF=float(relF.max()), median_relF=float(np.median(relF)), sec=time.time() - t0,
                       sigma_vs_F_selfcheck_db=float(selfc))
        if q == "s3":
            rows["per_exc"] = [dict(phi=float(ph[n]), pol=d["pols"][ip[n]], stored_dbsm=float(V.db(co_s[n])),
                                    recomputed_dbsm=float(V.db(co[n])), relF=float(relF[n])) for n in range(len(E))]
    out[path.split("/")[-1]] = dict(freq=d["freq"], N=int(d["rwg"]["tri_plus"].size), n_coef=len(E), **rows)
    print(json.dumps(out[path.split("/")[-1]], indent=1))
json.dump(out, open(sys.argv[0].replace("scripts/check1_result.py", "out/check1_result.json") if False else "out/check1_result.json", "w"), indent=1)
