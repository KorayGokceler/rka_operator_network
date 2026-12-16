"""Austin PRIME convergence study: table + plots from study/*/sigma_db.npz (errors recomputed with the fixed phi map)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rka_py.datagen.baseline import austin_error, load_austin

ROOT = Path(sys.argv[1])
REF = ROOT / "base_2p58" / "ref"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
db = json.loads((ROOT / "study" / "study.json").read_text())

rows = []
for name, r in db.items():
    s = np.load(ROOT / "study" / name / "sigma_db.npz")
    f = r["f_ghz"] * 1e9
    err = {}
    for pol in "VH":
        for kind, lab in (("ref_rcs", "ref"), ("meas.m1_rcs", "meas")):
            ph, rr, _ = load_austin(REF, kind, pol, f)
            err[f"{pol}_{lab}"] = austin_error(s["phi"], s[pol], ph, rr)
    r["errors_db"] = err
    rows.append((name, r))
(OUT / "study_fixed.json").write_text(json.dumps(dict(rows), indent=1))

print("| f (GHz) | Hedef kenar (mm) | N | Ort. kenar | Çözücü | Süre | Ort. iter. | VV–ref | VV–ölç | HH–ref | HH–ölç |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, r in sorted(rows, key=lambda x: (x[1]["f_ghz"], x[1]["N"], x[0])):
    sol = {"mom": "LU"}.get(r["method"], "MLFMA " + ("sıkı" if "tight" in name else "üretim"))
    it = f"{r['iters_mean']:.0f}" if r.get("iters_mean") else "–"
    e = r["errors_db"]
    print(f"| {r['f_ghz']} | {r['edge_target_mm']:.2f} | {r['N']:,} | λ/{r['mean_edge_per_lambda']:.0f} | {sol} | "
          f"{r['wall_s'] / 60:.1f} dk | {it} | {e['V_ref']:.2f} | {e['V_meas']:.2f} | {e['H_ref']:.2f} | {e['H_meas']:.2f} |")

# error vs N
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, fg in zip(axs, (2.58, 5.12)):
    rs = sorted([r for n, r in rows if r["f_ghz"] == fg and "tight" not in n], key=lambda r: r["N"])
    rs = list({r["N"]: r for r in rs}.values())
    N = [r["N"] for r in rs]
    for key, lab, st in (("V_ref", "VV – Austin referans", "o-"), ("H_ref", "HH – Austin referans", "s-"),
                         ("V_meas", "VV – ölçüm", "o--"), ("H_meas", "HH – ölçüm", "s--")):
        ax.plot(N, [r["errors_db"][key] for r in rs], st, label=lab)
    ax.set_title(f"{fg} GHz")
    ax.set_xlabel("Bilinmeyen sayısı N (RWG)")
    ax.grid(alpha=0.3)
axs[0].set_ylabel("Austin ortalama hata (dB)")
axs[0].legend(fontsize=8)
fig.suptitle("PRIME (IVA) – ağ yakınsaması: Austin hatası vs N")
fig.tight_layout()
fig.savefig(OUT / "austin_yakinsama.png", dpi=130)

# 5.12 GHz curves, finest mesh
best = max([(r["N"], n) for n, r in rows if r["f_ghz"] == 5.12 and "tight" not in n])[1]
coarse = min([(r["N"], n) for n, r in rows if r["f_ghz"] == 5.12])[1]
fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for ax, pol, lab in zip(axs, "VH", ("VV", "HH")):
    ph, rr, _ = load_austin(REF, "meas.m1_rcs", pol, 5.12e9)
    ax.plot(ph, rr, color="0.6", lw=0.8, label="Austin ölçüm")
    ph, rr, _ = load_austin(REF, "ref_rcs", pol, 5.12e9)
    ax.plot(ph, rr, "k", lw=1.2, label="Austin referans (ARCHIE-AIM)")
    for n, c in ((coarse, "tab:orange"), (best, "tab:blue")):
        s = np.load(ROOT / "study" / n / "sigma_db.npz")
        ax.plot(s["phi"], s[pol], color=c, lw=1.1, label=f"rka_solve N={db[n]['N']:,}")
    ax.set_ylabel(f"σ {lab} (dBsm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
axs[1].set_xlabel("φ (°, bizim çerçeve: 0 = kuyruk, 180 = burun)")
fig.suptitle("PRIME (IVA) 5,12 GHz, θ = 90°")
fig.tight_layout()
fig.savefig(OUT / "austin_5p12_karsilastirma.png", dpi=130)
print("plots:", OUT)
