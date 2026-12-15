"""Generates notebooks/surrogate_train_colab.ipynb  (python notebooks/make_surrogate_notebook.py)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# RKA Neural Operator — Colab GPU eğitimi

`rka_surrogate` paketini (RWG-akım operatör ağı) **GPU'da** eğitir. Veri parçaları (`*.h5`, TRUBA'da
`python -m rka_py.datagen` ile üretilmiş) Google Drive'a kopyalanmış olmalıdır.

**Akış:** Drive bağla → repo + paket kurulumu → GPU kontrolü → veri özeti (maliyet T) → eğitim
(TensorBoard) → kontrol noktaları Drive'a → değerlendirme grafikleri → (isteğe bağlı) aktif öğrenme
seçimi ve MLFMA için sıcak başlangıç dosyası.

| Bölüm | İş |
|---|---|
| 1 | Ayarlar, Drive, GPU |
| 2 | Repo + paket kurulumu |
| 3 | Veri özeti ve maliyet hesabı |
| 4 | Eğitim (config override'ları, TensorBoard) |
| 5 | Değerlendirme: σ(φ) tahmin/etiket, hata histogramı, hız-kazancı tablosu |
| 6 | Aktif öğrenme: sonraki simülasyon turu için seçim listesi |
| 7 | MLFMA sıcak başlangıç dosyası (`solver.initial_guess`) |
| 8 | Ölçekleme (N = 50k … 1M) bellek/hız ölçümü |
""")

md("## 1. Ayarlar, Drive ve GPU")
code(r'''
#@title Ayarlar { display-mode: "form" }
REPO_URL = "https://github.com/koraygokceler/rka_operator_network.git"  #@param {type:"string"}
BRANCH = "main"  #@param {type:"string"}
DRIVE_SHARDS = "/content/drive/MyDrive/rka/shards/*.h5"  #@param {type:"string"}
DRIVE_RUNS = "/content/drive/MyDrive/rka/runs"  #@param {type:"string"}
EXP_NAME = "rcs_operator_v1"  #@param {type:"string"}

import os, sys, subprocess, glob, json, time
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/rka_operator_network"
else:
    ROOT = os.environ.get("RKA_ROOT", os.path.abspath(".."))
    DRIVE_RUNS = os.environ.get("RKA_RUNS", os.path.join(ROOT, "build", "surrogate_runs"))
os.makedirs(DRIVE_RUNS, exist_ok=True)

def sh(cmd, cwd=None, quiet=False):
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(p.stdout[-6000:]); raise RuntimeError(f"Komut başarısız ({p.returncode}): {cmd}")
    if not quiet and p.stdout.strip(): print(p.stdout.strip()[-1500:])
    return p.stdout

print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo 'GPU YOK: Çalışma zamanı > Çalışma zamanı türünü değiştir > GPU'", quiet=True))
''')

md("## 2. Repo ve paket kurulumu")
code(r'''
if IN_COLAB and not os.path.isdir(ROOT):
    sh(f"git clone --depth 1 -b {BRANCH} {REPO_URL} {ROOT}")
sh(f"{sys.executable} -m pip install -q -e {ROOT}/surrogate")        # torch Colab'da hazır; lightning/h5py/scipy kurulur
import torch, rka_surrogate
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
''')

md("## 3. Veri özeti ve maliyet")
code(r'''
import numpy as np
from rka_surrogate.data import RcsDataset, expand_shards, read_shard_info
files = expand_shards(DRIVE_SHARDS)
info = read_shard_info(files[0])
print(f"{len(files)} parça | aile: {info.family} | f: {info.freqs/1e9} GHz | uyarım: {info.theta.size} açı x {len(info.pols)} pol")
for split in ("train", "val", "test", "ood"):
    try:
        ds = RcsDataset(DRIVE_SHARDS, dict(preload=False), splits=[split], mode="none")
    except ValueError:
        continue
    spent, full = ds.label_cost()
    print(f"{split:6s}: {len(ds.designs):4d} tasarım | etiket maliyeti (tam) = {full/3600:.2f} CPU-saat")
''')

md(r"""
## 4. Eğitim

Aşağıdaki form config'i (`surrogate/configs/base.yaml`) üzerine yazar. Anahtarlar:

* `token_budget` — ağın çalıştığı model-ağı büyüklüğü (token sayısı). Çözücü ağı N'den bağımsızdır.
* `label_fraction` — her tasarımın yalnız bu kadar kısmı etiketli (kısmi etiket; bütçe/doğruluk deneyi).
* `ensemble` — K model (derin topluluk) → belirsizlik / aktif öğrenme.
* `precision` — GPU'da `bf16-mixed` hızlıdır; uzak alan integrali yine fp32/fp64'te çalışır.
""")
code(r'''
#@title Eğitim ayarları { display-mode: "form" }
TOKEN_BUDGET = 2048  #@param {type:"integer"}
LABEL_FRACTION = 1.0  #@param {type:"number"}
MAX_EPOCHS = 200  #@param {type:"integer"}
DIM = 128  #@param {type:"integer"}
N_BLOCKS = 3  #@param {type:"integer"}
BATCH_SIZE = 2  #@param {type:"integer"}
ENSEMBLE = 1  #@param {type:"integer"}
PRECISION = "bf16-mixed"  #@param ["32-true", "bf16-mixed"]
GRAD_CHECKPOINT = False  #@param {type:"boolean"}
LR = 1e-3  #@param {type:"number"}

RUN_DIR = os.path.join(DRIVE_RUNS, EXP_NAME)
overrides = [
    f"data.shards={DRIVE_SHARDS}", f"data.token_budget={TOKEN_BUDGET}", f"data.label_fraction={LABEL_FRACTION}",
    f"data.batch_size={BATCH_SIZE}", f"data.num_workers=2", f"data.cache_dir={RUN_DIR}/feature_cache",
    f"model.dim={DIM}", f"model.n_blocks={N_BLOCKS}", f"model.grad_checkpoint={str(GRAD_CHECKPOINT).lower()}",
    f"train.max_epochs={MAX_EPOCHS}", f"train.lr={LR}", f"train.precision={PRECISION}", f"train.ensemble={ENSEMBLE}",
    f"exp_name={EXP_NAME}", f"log_dir={DRIVE_RUNS}",
]
print("\n".join(overrides))
''')
code(r'''
%load_ext tensorboard
%tensorboard --logdir {DRIVE_RUNS}
''')
code(r'''
cmd = f"{sys.executable} -m rka_surrogate.train --config {ROOT}/surrogate/configs/base.yaml --override " + " ".join(f"'{o}'" for o in overrides)
resume = os.path.join(RUN_DIR, "last.ckpt")
if os.path.isfile(resume) and ENSEMBLE == 1:      # Colab kesilirse kaldığı yerden devam
    cmd += f" --resume {resume}"
t0 = time.time()
proc = subprocess.Popen(cmd, shell=True, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
for line in proc.stdout:
    print(line, end="")
print("\nbitti:", proc.wait(), f"| {(time.time()-t0)/60:.1f} dk | kontrol noktaları: {RUN_DIR}")
''')

md(r"""
## 5. Değerlendirme

Test tasarımları tam simüle edilmiş referanstır (maliyeti bütçeye **sayılmaz**). Raporlanan ölçütler:
σ RMS dB hatası (Austin −80 dBsm eşiği üstü), burun ±30° sektör ortalaması hatası, sektör ortalamalarının
tasarımlar arası Spearman sıralaması; maliyet: `T_full / (T_sim + T_eğitim + T_çıkarım)`.
""")
code(r'''
from rka_surrogate import evaluate
report = evaluate.main(["--runs", RUN_DIR, "--shards", DRIVE_SHARDS, "--test-splits", "test",
                        "--device", "cuda" if torch.cuda.is_available() else "cpu", "--out", os.path.join(RUN_DIR, "eval_report.json")])
''')
code(r'''
import matplotlib.pyplot as plt
from rka_surrogate.config import to_plain
from rka_surrogate.inference import Ensemble
from rka_surrogate.metrics import dbsm

dev = "cuda" if torch.cuda.is_available() else "cpu"
ens = Ensemble([RUN_DIR], dev)
dcfg = to_plain(ens.cfg["data"]); dcfg.update(label_fraction=1.0, shards=DRIVE_SHARDS)
test = RcsDataset(DRIVE_SHARDS, dcfg, splits=["test"], mode="eval", with_coefficients=False)
pred = ens.predict(test)
label = np.stack([test.designs[d]["sigma"][f] for d, f in test.items])
mask = np.stack([test.designs[d]["mask"][f] for d, f in test.items])
pol = pred["pol"]; phi = pred["phi"]

n_show = min(6, len(test.items))
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
for ax, i in zip(axes.ravel(), np.linspace(0, len(test.items) - 1, n_show).astype(int)):
    for p, c in ((0, "C0"), (1, "C1")):
        sel = (pol[i] == p) & mask[i]
        o = np.argsort(phi[i][sel])
        ax.plot(phi[i][sel][o], dbsm(label[i][sel][o][:, p]), c, lw=1.5, label=f"etiket (tx {'θ' if p == 0 else 'φ'})")
        ax.plot(phi[i][sel][o], dbsm(pred["sigma"][i][sel][o][:, p]), c + "--", lw=1.5, label="tahmin")
        if pred["unc_db"][i].any():
            u = pred["unc_db"][i][sel][o]; m_ = dbsm(pred["sigma"][i][sel][o][:, p])
            ax.fill_between(phi[i][sel][o], m_ - 2 * u, m_ + 2 * u, color=c, alpha=0.15)
    d, f = test.items[i]
    ax.set_title(f"{test.designs[d]['id']} | f = {test.info.freqs[f]/1e9:.2f} GHz"); ax.set_xlabel("φ [°]"); ax.grid(alpha=.3)
axes[0, 0].set_ylabel("σ [dBsm]"); axes[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.show()

err = dbsm(pred["sigma"]) - dbsm(label)
cop = np.take_along_axis(err, pol[..., None].astype(int), -1)[..., 0]
ok = mask & (np.take_along_axis(dbsm(label), pol[..., None].astype(int), -1)[..., 0] > -80)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(cop[ok], bins=60); ax[0].set_xlabel("dB hatası (eş-kutup, > −80 dBsm)"); ax[0].set_title(f"RMS = {np.sqrt(np.mean(cop[ok]**2)):.2f} dB")
if pred["unc_db"].any():
    ax[1].scatter(pred["unc_db"][ok], np.abs(cop[ok]), s=3, alpha=.3); ax[1].set_xlabel("belirsizlik (topluluk std, dB)"); ax[1].set_ylabel("|hata| [dB]")
plt.tight_layout(); plt.show()
''')

md(r"""
## 6. Aktif öğrenme — sonraki simülasyon turu

Aday havuzu: etiketsiz (yalnız `vertices` içeren) ya da kısmen etiketli tasarımlar. Sıralama:
belirsizlik / tahmini maliyet. Çıktı JSON, TRUBA tarafındaki veri üretim betiğine verilir.
""")
code(r'''
BUDGET_HOURS = 10  #@param {type:"number"}
from rka_surrogate import acquire
acquire.main(["--runs", RUN_DIR, "--pool-shards", DRIVE_SHARDS, "--block-angles", "10",
              "--budget-seconds", str(BUDGET_HOURS * 3600), "--device", dev, "--out", os.path.join(RUN_DIR, "selection.json")])
''')

md(r"""
## 7. MLFMA için sıcak başlangıç dosyası

`export_guess` eğitilmiş modelin RWG katsayı tahminlerini `solver.initial_guess` biçiminde yazar
(`docs/contracts/solver_cli.md`). `rka_solve` bu vektörleri GMRES başlangıç tahmini olarak kullanır.
""")
code(r'''
SHARD_FOR_GUESS = files[0]; DESIGN_ID = ""  #@param {type:"string"}
if DESIGN_ID:
    sh(f"{sys.executable} -m rka_surrogate.export_guess --run {RUN_DIR} --shard {SHARD_FOR_GUESS} --design {DESIGN_ID} "
       f"--freq-index 0 --out {RUN_DIR}/guess_{DESIGN_ID}.h5")
''')

md("## 8. Ölçekleme (N = 50k … 1M)")
code(r'''
sh(f"{sys.executable} -m rka_surrogate.scaling --sizes 50000 200000 1000000 --tokens 4096 --exc 16 --threads 4 --backward-max 200000")
''')

md(r"""
## 9. Mimari taraması (docs/SURROGATE_RESEARCH.md §5)
Aynı veri ve bütçeyle `surrogate/configs/sweeps/arch_v1.yaml`'deki varyantlar (galerkin / transolver / anchor, ±head_mix)
eğitilip val/test/ood'da karşılaştırılır. Çıktı Drive'a yazılır; oturum koparsa **aynı hücreyi tekrar çalıştırın**: biten
koşular atlanır, yarım kalan `last.ckpt`'den sürer. Bir oturuma sığmazsa `ONLY` ile bölün. Önce `SMOKE=True` ile 50 adım
deneyin (bellek / hız kontrolü). Sonuçta oluşan `results.md` dosyasını paylaşın.
""")
code(r'''
ONLY = "galerkin anchor"  #@param {type:"string"}
SMOKE = True  #@param {type:"boolean"}
SWEEP_OUT = os.path.join(DRIVE_RUNS, "sweeps", "arch_v1" + ("_smoke" if SMOKE else ""))
args = ["--sweep", f"{ROOT}/surrogate/configs/sweeps/arch_v1.yaml", "--shards", DRIVE_SHARDS, "--out", SWEEP_OUT,
        "--override", "data.cache_dir=/content/feature_cache"] + (["train.max_steps=50"] if SMOKE else [])
if ONLY.strip():
    args += ["--only"] + ONLY.split()
sh(f"{sys.executable} -m rka_surrogate.sweep " + " ".join(f"'{a}'" for a in args))
print(open(os.path.join(SWEEP_OUT, "results.md")).read())
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU",
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}}
nbf.write(nb, "surrogate_train_colab.ipynb" if __name__ != "__main__" else __file__.replace("make_surrogate_notebook.py", "surrogate_train_colab.ipynb"))
print("surrogate_train_colab.ipynb written")
