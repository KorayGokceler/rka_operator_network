"""Where along the body does the backscatter come from? Per-triangle contributions to the monostatic far field
(centroid rule) binned along the line of sight (down-range) -> 'range profile'. Also: share of each region.
Usage: python range_profile.py result.h5 out.png exc..."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = V.load_result(sys.argv[1]); out = sys.argv[2]; excs = [int(x) for x in sys.argv[3:]]
v, t = d["v"], d["t"]; k = 2 * np.pi * d["freq"] / V.C0
area, n, c = V.tri_geom(v, t)
cols = ["#257de0", "#f47230", "#00b894"]
fig, ax = plt.subplots(1, 1, figsize=(8, 4))
res = {}
for i, e in enumerate(excs):
    th, ph, pol, ia, ip = V.exc_angles(d, e)
    J = V.triangle_currents(d["coef"][list(d["cidx"]).index(e)], v, t, d["rwg"])
    rh, thv, phv = V.sph(th, ph)
    p = thv if pol == "theta" else phv
    s = -1j * k * V.ETA0 / (4 * np.pi)
    contrib = s * (J @ p) * area * np.exp(1j * k * (c @ rh))     # co-pol F contributions
    rng = -(c @ rh)                                                # down-range (0 = closest to the radar)
    rng -= rng.min()
    bins = np.arange(0, rng.max() + 0.004, 0.004)                 # 4 mm cells (~ lambda/7.5 at 10 GHz)
    idx = np.digitize(rng, bins) - 1
    prof = np.array([contrib[idx == b].sum() for b in range(len(bins))])
    tot = contrib.sum()
    ax.plot(bins * 100, 10 * np.log10(4 * np.pi * np.abs(prof) ** 2 + 1e-30), color=cols[i], lw=2,
            label=f"φ={ph:g}°, {pol}-pol (toplam {V.db(4*np.pi*abs(tot)**2):.1f} dBsm)")
    # x-regions (body axis)
    reg = {"burun x<4 cm": c[:, 0] < 0.04, "ön gövde/hava alığı 4-10 cm": (c[:, 0] >= 0.04) & (c[:, 0] < 0.10),
           "kanat bölgesi 10-17 cm": (c[:, 0] >= 0.10) & (c[:, 0] < 0.17), "kuyruk x>17 cm": c[:, 0] >= 0.17}
    res[f"phi{ph:g}_{pol}"] = dict(total_dbsm=float(V.db(4 * np.pi * abs(tot) ** 2)),
        regions_dbsm={kk: float(V.db(4 * np.pi * abs(contrib[m].sum()) ** 2)) for kk, m in reg.items()},
        stored_dbsm=float(V.db(d["sigma"][ia, ip, ip])))
ax.set_xlabel("menzil (radar tarafından ölçülen derinlik) [cm]"); ax.set_ylabel("menzil hücresi katkısı [dBsm]")
ax.set_ylim(-75, -15); ax.grid(color="#e5e5e5", lw=0.6); ax.legend(frameon=False, fontsize=9)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.set_title(f"Menzil profili, {d['freq']/1e9:g} GHz: yansıma gövdenin neresinden geliyor?", fontsize=11)
fig.tight_layout(); fig.savefig(out, dpi=120)
print(json.dumps(res, indent=1))
json.dump(res, open(out.replace(".png", ".json").replace("img/", "out/"), "w"), indent=1)
