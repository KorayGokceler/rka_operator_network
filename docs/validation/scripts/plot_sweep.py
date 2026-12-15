"""Check 2 figure: MoM/MLFMA sigma(phi) at 10 GHz (both co-pols) vs the PO estimate; stored shard-setting points.
Usage: python plot_sweep.py sweep10.h5 po_sweep.npz prime10.h5 prime15.h5 out.png"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sw, po, p10, p15 = V.load_result(sys.argv[1]), np.load(sys.argv[2]), V.load_result(sys.argv[3]), V.load_result(sys.argv[4])
out = sys.argv[5]
fig, ax = plt.subplots(1, 1, figsize=(10, 4.8))
S = sw["sigma"]
ax.plot(po["phi"], V.db(po["f10"]), color="#999999", lw=1.5, label="Fiziksel Optik tahmini (iki kutuplama için aynı)")
ax.plot(sw["phi"], V.db(S[:, 0, 0]), color="#257de0", lw=2, marker="o", ms=4, label="MLFMA, theta-pol (VV)")
ax.plot(sw["phi"], V.db(S[:, 1, 1]), color="#f47230", lw=2, marker="o", ms=4, label="MLFMA, phi-pol (HH)")
ax.plot(p10["phi"], V.db(p10["sigma"][:, 0, 0]), ls="none", marker="s", ms=9, mfc="none", mec="#257de0", mew=1.5,
        label="kayıtlı 10 GHz çözüm (VV)")
ax.plot(p10["phi"], V.db(p10["sigma"][:, 1, 1]), ls="none", marker="s", ms=9, mfc="none", mec="#f47230", mew=1.5,
        label="kayıtlı 10 GHz çözüm (HH)")
ax.set_xlim(0, 180); ax.set_xticks(range(0, 181, 30)); ax.set_ylim(-60, -5)
ax.set_xlabel("φ [derece]   (0° = arkadan / kuyruk,  90° = yandan,  180° = önden / burun)")
ax.set_ylabel("σ [dBsm]")
ax.grid(color="#e5e5e5", lw=0.6); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title("PRIME taban geometrisi, 10 GHz, θ = 90°: monostatik RKA", fontsize=11)
fig.tight_layout(); fig.savefig(out, dpi=120)
# numbers
ix = {float(p): i for i, p in enumerate(sw["phi"])}
res = dict(
    sweep_vs_stored_db=[dict(phi=float(p), pol=pol, d=float(V.db(S[ix[float(p)], ip, ip]) - V.db(p10["sigma"][i, ip, ip])))
                        for i, p in enumerate(p10["phi"]) if float(p) in ix for ip, pol in enumerate(["theta", "phi"])],
    peak_vv=dict(phi=float(sw["phi"][np.argmax(S[:, 0, 0])]), dbsm=float(V.db(S[:, 0, 0].max()))),
    peak_hh=dict(phi=float(sw["phi"][np.argmax(S[:, 1, 1])]), dbsm=float(V.db(S[:, 1, 1].max()))),
    median_vv=float(np.median(V.db(S[:, 0, 0]))), median_hh=float(np.median(V.db(S[:, 1, 1]))),
    po_peak=dict(phi=float(po["phi"][np.argmax(po["f10"])]), dbsm=float(V.db(po["f10"].max()))),
    po_median=float(np.median(V.db(po["f10"]))),
    sector_mean_dbsm={name: {pol: float(V.db(np.mean(S[(sw["phi"] >= a) & (sw["phi"] <= b), ip, ip])))
                             for ip, pol in enumerate(["VV", "HH"])} | {"PO": float(V.db(np.mean(po["f10"][(po["phi"] >= a) & (po["phi"] <= b)])))}
                      for name, (a, b) in {"kuyruk 0-30": (0, 30), "yan 60-120": (60, 120), "burun 150-180": (150, 180)}.items()},
    freq_trend_stored=[dict(phi=float(p), pol=pol, s10=float(V.db(p10["sigma"][i, ip, ip])), s15=float(V.db(p15["sigma"][i, ip, ip])))
                       for i, p in enumerate(p10["phi"]) for ip, pol in enumerate(["VV", "HH"])],
)
# xpol at 0 / 180 and reciprocity over the sweep
pk = S.max()
res["xpol_0_180_rel_peak_db"] = [float(V.db(max(S[j, 0, 1], S[j, 1, 0]) / pk)) for j in (0, len(sw["phi"]) - 1)]
m = np.maximum(S[:, 0, 1], S[:, 1, 0]) > pk * 1e-4
res["reciprocity_db_max"] = float(np.max(np.abs(V.db(S[m, 0, 1]) - V.db(S[m, 1, 0]))))
res["reciprocity_db_median"] = float(np.median(np.abs(V.db(S[m, 0, 1]) - V.db(S[m, 1, 0]))))
print(json.dumps(res, indent=1))
json.dump(res, open("out/check2_sweep.json", "w"), indent=1)
