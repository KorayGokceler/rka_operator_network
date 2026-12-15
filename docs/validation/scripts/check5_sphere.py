"""Check 5: PEC sphere (r = 0.1 m) vs exact Mie series. Usage: python check5_sphere.py bistatic.h5 mono.h5 out.png"""
import sys, os, json
import numpy as np, h5py
sys.path.insert(0, os.path.dirname(__file__))
for _p in (os.path.join(os.path.dirname(__file__), "..", "..", "..", "python"),          # repo: docs/validation/scripts
           os.path.join(os.path.dirname(__file__), "..", "..", "wt_valid", "python")):   # scratch layout
    if os.path.isdir(os.path.join(_p, "rka_py")):
        sys.path.insert(0, _p)
import vlib as V
from rka_py.analytic.mie import mie_pec_bistatic, mie_pec_rcs
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = 0.1
res = {}
with h5py.File(sys.argv[1], "r") as f:
    S = f["rcs/sigma_m2"][()]            # (Na, Np, No, 2)
    oth, oph = f["rcs/obs_theta_deg"][()], f["rcs/obs_phi_deg"][()]
    fr = float(f["meta"].attrs["frequency_hz"]); N = int(f["meta"].attrs["n_unknowns"])
    it = f["convergence/iterations"][()]; secs = float(f["meta"].attrs["total_seconds"])
mie = mie_pec_bistatic(R, fr, oth, oph)
ka = 2 * np.pi * fr / V.C0 * R
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
errs = []
for j, (cut, rx, name) in enumerate([(0.0, 0, "E-düzlemi (φ=0°, σ_θθ)"), (90.0, 1, "H-düzlemi (φ=90°, σ_φφ)")]):
    m = np.isclose(oph, cut)
    s_mom = S[0, 0, m, rx]
    s_mie = mie["sigma_theta_theta" if rx == 0 else "sigma_phi_theta"][m]
    # mie_pec_bistatic 'theta' tx at theta_i=0, phi_i=0 is E || x; the solver's tx 'theta' at (0,0) is theta_hat(0,0)= x.
    e = V.db(s_mom) - V.db(s_mie)
    keep = V.db(s_mie) > V.db(s_mie.max()) - 40
    errs.append(np.abs(e[keep]))
    ax = axes[j]
    ax.plot(oth[m], V.db(s_mie), color="#999999", lw=3, label="Mie (tam analitik)")
    ax.plot(oth[m], V.db(s_mom), color="#257de0", lw=1.5, ls="--", label=f"rka_solve MLFMA (N={N})")
    ax.set_xlabel("gözlem açısı θ [derece]  (0 = geri saçılma, 180 = ileri)"); ax.set_ylabel("σ [dBsm]")
    ax.set_title(f"{name}: ort. |hata| {np.mean(np.abs(e[keep])):.2f} dB, maks {np.max(np.abs(e[keep])):.2f} dB", fontsize=10)
    ax.grid(color="#e5e5e5", lw=0.6); ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    res[name] = dict(mean_abs_db=float(np.mean(np.abs(e[keep]))), max_abs_db=float(np.max(np.abs(e[keep]))),
                     rms_db=float(np.sqrt(np.mean(e[keep] ** 2))), backscatter_err_db=float(e[0]))
fig.suptitle(f"PEC küre, a = 10 cm, {fr/1e9:g} GHz (ka = {ka:.1f}), üretim ayarları (MLFMA 3 hane, GMRES tol 1e-3)", fontsize=11)
fig.tight_layout(); fig.savefig(sys.argv[3], dpi=120)
res["bistatic"] = dict(freq=fr, ka=ka, N=N, iterations=it.tolist(), total_seconds=secs)
if len(sys.argv) > 4 or os.path.exists(sys.argv[2]):
    d = V.load_result(sys.argv[2])
    rows = []
    for i, (th, ph) in enumerate(zip(d["theta"], d["phi"])):
        for ip, pol in enumerate(d["pols"]):
            mm = mie_pec_rcs(R, d["freq"], th, ph, pol, th, ph)["sigma_co"]
            rows.append(float(V.db(d["sigma"][i, ip, ip]) - V.db(mm)))
    res["mono_dense_mom"] = dict(freq=d["freq"], ka=2 * np.pi * d["freq"] / V.C0 * R, N=int(d["rwg"]["tri_plus"].size),
                                 method=str(d["meta"]["method"]), err_db=rows)
print(json.dumps(res, indent=1))
json.dump(res, open("out/" + os.path.basename(sys.argv[3]).replace(".png", ".json"), "w"), indent=1)
