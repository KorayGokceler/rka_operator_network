"""Check 3: surface currents from the stored RWG coefficients vs Physical Optics (J_PO = 2 n x H_inc on lit,
visible triangles, 0 in shadow). Usage: python check3_currents.py result.h5 out_prefix exc1 exc2 ..."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path, prefix = sys.argv[1], sys.argv[2]
excs = [int(x) for x in sys.argv[3:]]
d = V.load_result(path)
v, t, rwg = d["v"], d["t"], d["rwg"]
k = 2 * np.pi * d["freq"] / V.C0
area, n, c = V.tri_geom(v, t)
# sharp-edge triangles: some neighbour normal deviates by > 30 deg
tp, tm = rwg["tri_plus"], rwg["tri_minus"]
cosang = np.einsum("ij,ij->i", n[tp], n[tm])
edge_tri = np.zeros(t.shape[0], bool)
sharp = cosang < np.cos(np.deg2rad(30))
edge_tri[tp[sharp]] = True; edge_tri[tm[sharp]] = True
J0 = 1 / V.ETA0 * 2          # |J_PO| at normal incidence, E0 = 1 V/m
res = {}
cidx = list(d["cidx"])
fig, axes = plt.subplots(len(excs), 4, figsize=(19, 4.6 * len(excs)),
                         gridspec_kw=dict(width_ratios=[1, 1, 1, 0.8]))
fig.patch.set_facecolor("white")
cmap = matplotlib.colormaps["Blues"]
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", cmap(np.linspace(0.08, 1, 256)))
for row, e in enumerate(excs):
    th, ph, pol, ia, ip = V.exc_angles(d, e)
    I = d["coef"][cidx.index(e)]
    J = V.triangle_currents(I, v, t, rwg)
    Jpo, _ = V.po_currents(v, t, k, th, ph, pol)
    vis = V.visible(v, t, th, ph)
    Jpo[~vis] = 0
    rh, _, _ = V.sph(th, ph)
    cosi = n @ rh
    aJ, aP = np.linalg.norm(J, axis=1), np.linalg.norm(Jpo, axis=1)
    lit = vis & (cosi > 0.5) & ~edge_tri
    shadow = (cosi < -0.5) & ~edge_tri
    rho = abs(np.sum(np.einsum("ij,ij->i", J[lit], Jpo[lit].conj()) * area[lit])) / np.sqrt(
        np.sum(aJ[lit] ** 2 * area[lit]) * np.sum(aP[lit] ** 2 * area[lit]))
    ratio = aJ[lit] / aP[lit]
    r = dict(phi=float(ph), pol=pol, freq_ghz=d["freq"] / 1e9,
             n_lit=int(lit.sum()), n_shadow=int(shadow.sum()), n_edge=int(edge_tri.sum()),
             lit_ratio_median=float(np.median(ratio)), lit_ratio_p10=float(np.percentile(ratio, 10)),
             lit_ratio_p90=float(np.percentile(ratio, 90)), lit_complex_corr=float(rho),
             shadow_median_rel_J0_db=float(20 * np.log10(np.median(aJ[shadow]) / J0)),
             lit_median_rel_J0_db=float(20 * np.log10(np.median(aJ[lit]) / J0)),
             edge_median_rel_J0_db=float(20 * np.log10(np.median(aJ[edge_tri & (cosi > -0.2)]) / J0)),
             edge_p90_rel_J0_db=float(20 * np.log10(np.percentile(aJ[edge_tri & (cosi > -0.2)], 90) / J0)))
    res[f"phi{ph:g}_{pol}"] = r
    print(json.dumps(r))
    # ---- plots
    jdb = 20 * np.log10(np.maximum(aJ, 1e-12) / J0)
    pdb = 20 * np.log10(np.maximum(aP, 1e-12) / J0)
    vmin, vmax = -25, 5
    proj_u = np.array([-np.sin(np.deg2rad(ph)), np.cos(np.deg2rad(ph)), 0.0])   # screen-right
    up = np.array([0, 0, 1.0])
    for col, (vals, sel, title, sgn) in enumerate([
            (jdb, cosi > -0.05, f"MoM |J| (dalganın geldiği taraftan)", 1),
            (pdb, cosi > -0.05, "Fiziksel Optik |J_PO| (aynı görünüm)", 1),
            (jdb, cosi < 0.05, "MoM |J| (arka / gölge taraf)", -1)]):
        ax = axes[row, col]
        # orthographic view along -rh (from the source) or +rh (from behind), slight elevation
        el = np.deg2rad(20)
        view = sgn * (np.cos(el) * rh + np.sin(el) * up); view /= np.linalg.norm(view)
        right = np.cross(up, view); right /= np.linalg.norm(right); upv = np.cross(view, right)
        P = v[t]; X = P @ right; Y = P @ upv; depth = (c @ view)
        order = np.argsort(depth)          # painter's algorithm: far first
        from matplotlib.collections import PolyCollection
        polys = np.stack([X, Y], -1)[order]
        pc = PolyCollection(polys, array=np.clip(vals[order], vmin, vmax), cmap=cmap, clim=(vmin, vmax),
                            edgecolors="none")
        ax.add_collection(pc); ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"φ={ph:g}°, {pol}-pol, {d['freq']/1e9:g} GHz\n{title}", fontsize=10)
        if col == 2:
            cb = fig.colorbar(pc, ax=ax, fraction=0.035, pad=0.01)
            cb.set_label("|J| / (2|H_inc|)  [dB]")
    ax = axes[row, 3]
    bins = np.linspace(-40, 15, 56)
    shadow_any = (cosi < -0.5) & ~edge_tri
    for sel, col_, lab in ((lit, "#257de0", "aydınlık düz yüzey (PO: ≈0 dB)"),
                           (shadow_any, "#00b894", "gölge düz yüzey (PO: 0 akım)"),
                           (edge_tri & (cosi > -0.2), "#f47230", "keskin kenar üçgenleri")):
        ax.hist(jdb[sel], bins=bins, histtype="step", lw=2, color=col_, density=True, label=lab)
    ax.axvline(np.median(pdb[lit]), color="#666666", lw=1, ls="--")
    ax.text(np.median(pdb[lit]) + 0.8, ax.get_ylim()[1] * 0.35, "PO (aydınlık taraf)", fontsize=8, color="#666666", rotation=90)
    ax.set_xlabel("|J_MoM| / (2|H_inc|)  [dB]"); ax.set_ylabel("üçgen oranı (yoğunluk)")
    ax.set_title(f"aydınlık: medyan |J|/|J_PO| = {r['lit_ratio_median']:.2f}, korelasyon {rho:.2f}\n"
                 f"gölge medyanı {r['shadow_median_rel_J0_db']:.0f} dB", fontsize=10)
    ax.grid(color="#e5e5e5", lw=0.6); ax.legend(fontsize=8, loc="upper left", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(prefix + ".png", dpi=110)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(prefix)), "..", "out", os.path.basename(prefix) + ".json"), "w"), indent=1)
