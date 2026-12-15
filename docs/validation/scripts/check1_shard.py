"""Check 1 (surrogate dataset shard, rka-surrogate format): recompute monostatic sigma from the stored (float32) RWG
coefficients of every stored excitation and compare with the stored sigma; also reciprocity (sigma_theta,phi ==
sigma_phi,theta in backscatter) and the cross-pol null at phi = 0 / 180 deg (left-right mirror symmetry).
Usage: python check1_shard.py shard.h5 [max_designs]"""
import sys, json, os
import numpy as np, h5py
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V

path = sys.argv[1]; nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
f = h5py.File(path, "r")
pols = [p.decode() if isinstance(p, bytes) else str(p) for p in f.attrs["polarizations"]]
phi, theta, freqs = f.attrs["phi_deg"], f.attrs["theta_deg"], f.attrs["frequencies_hz"]
npol = len(pols)
top = f["topology"]; t = top["triangles"][()]; rwg = {k: top["rwg/" + k][()] for k in top["rwg"]}
dco, relF, recip, xnull, dcopol_all = [], [], [], [], []
ids = sorted(f["designs"])[:nmax]
for did in ids:
    g = f["designs/" + did]
    if g.attrs.get("status") != "ok":
        continue
    v = g["vertices"][()].astype(float)
    cidx = g["coeff_exc_index"][()]
    S = g["sigma_m2"][()].astype(float); Fs = g["far_field_re"][()] + 1j * g["far_field_im"][()]
    for fi, fr in enumerate(freqs):
        k = 2 * np.pi * fr / V.C0
        C = g["coeff_re"][fi].astype(float) + 1j * g["coeff_im"][fi].astype(float)
        ok = np.isfinite(C).all(1)
        ia, ip = cidx // npol, cidx % npol
        F = V.far_field_mono(v, t, rwg, C[ok], k, theta[ia[ok]], phi[ia[ok]])
        Fst = Fs[fi, ia[ok], ip[ok], :]
        sig = 4 * np.pi * np.abs(F) ** 2
        co = sig[np.arange(ok.sum()), ip[ok]]; co_s = S[fi, ia[ok], ip[ok], ip[ok]]
        dco += list(np.abs(V.db(co) - V.db(co_s)))
        relF += list(np.linalg.norm(F - Fst, axis=1) / np.linalg.norm(Fst, axis=1))
        # reciprocity: S[a, tx=theta, rx=phi] vs S[a, tx=phi, rx=theta]   (backscatter: S_pq = S_qp)
        a, b = S[fi, :, 0, 1], S[fi, :, 1, 0]
        peak = S[fi].max()
        m = np.maximum(a, b) > peak * 1e-4          # within 40 dB of the peak
        recip += list(np.abs(V.db(a[m]) - V.db(b[m])))
        for j in (0, len(phi) - 1):
            xnull.append(float(V.db(max(S[fi, j, 0, 1], S[fi, j, 1, 0]) / peak)))
res = dict(file=os.path.basename(path), designs=len(ids), n_sigma_compared=len(dco),
           copol_db_max=float(np.max(dco)), copol_db_median=float(np.median(dco)), copol_db_p99=float(np.percentile(dco, 99)),
           relF_max=float(np.max(relF)), relF_median=float(np.median(relF)),
           reciprocity_db_max=float(np.max(recip)), reciprocity_db_median=float(np.median(recip)), n_recip=len(recip),
           xpol_null_at_0_180_db_rel_peak_max=float(np.max(xnull)), xpol_null_median=float(np.median(xnull)))
print(json.dumps(res, indent=1))
json.dump(res, open(f"out/check1_shard_{os.path.basename(path)}.json", "w"), indent=1)
