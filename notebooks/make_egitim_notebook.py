"""Writes notebooks/rka_egitim.ipynb: train the presentation surrogate on Colab from ONE cell (resumable).

    python notebooks/make_egitim_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

INTRO = """# RKA modeli eğitimi — Colab (tek hücre)

**Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU (A100 ya da L4)**, sonra hücreyi çalıştırın.

* Shard'lar Drive'dan (`MyDrive/rka/shards`) Colab'in yerel diskine kopyalanır (Drive'dan doğrudan okumak yavaştır).
* Model Drive'a yazılır: `MyDrive/rka/models/prime_akim/<varyant>/s0`. Bağlantı koparsa **hücreyi yeniden çalıştırın**:
  eğitim son kayıttan (`last.ckpt`) devam eder; kopyalanmış shard'lar ve özellik önbelleği yeniden kullanılır.
* Hassasiyet, adım sayısı ve veri yükleyici sayısı GPU'ya göre otomatik seçilir; checkpoint seçimi doğrulama yüzey
  akımı hatasına (`val/coef_rel`) göredir. Sonunda val/test/ood için σ (dB) ve akım hatası tablosu yazılır.
* Eğitim bitince model, sunum arayüzünde (`rka_sunum.ipynb`) **otomatik** görünür.
"""

CELL = r'''#@title ▶ Modeli eğit (Colab) { display-mode: "form" }
BRANCH = "demo/sunum"  #@param {type:"string"}
SHARDS_DRIVE = "/content/drive/MyDrive/rka/shards"  #@param {type:"string"}
OUT = "/content/drive/MyDrive/rka/models/prime_akim"  #@param {type:"string"}
VARYANT = "akim_T4096"  #@param ["akim_T4096", "akim_T8192"]
SURE_SAAT = 3.0  #@param {type:"number"}
ADIM = 0  #@param {type:"integer"}
REPO_URL = "https://github.com/koraygokceler/rka_operator_network.git"

import os, sys, subprocess, time, json, glob, shutil, threading, multiprocessing
T0 = time.time()
IN_COLAB = "google.colab" in sys.modules
ROOT = "/content/rka_operator_network" if IN_COLAB else os.environ.get("RKA_ROOT", os.path.abspath(".."))
LOCAL = "/content/rka_work" if IN_COLAB else os.environ.get("RKA_LOCAL", os.path.join(ROOT, "build", "egitim"))
os.makedirs(LOCAL, exist_ok=True)

def sh(cmd, cwd=None):
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        print(p.stdout[-5000:]); raise RuntimeError(f"Komut başarısız: {cmd}")
    return p.stdout.strip()

def step(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} dk] {msg}", flush=True)

# 1) Drive + kod + paketler
if IN_COLAB and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")
if IN_COLAB:
    if not os.path.isdir(os.path.join(ROOT, ".git")):
        sh(f"git clone -q --depth 20 -b {BRANCH} {REPO_URL} {ROOT}")
    else:
        sh(f"git -C {ROOT} fetch -q --depth 20 origin {BRANCH} && git -C {ROOT} reset -q --hard FETCH_HEAD")
    if not os.path.exists("/content/.rka_pip_ok"):
        sh(f"{sys.executable} -m pip install -q -e {ROOT}/python -e {ROOT}/surrogate 'pytorch-lightning>=2.0' pyyaml h5py")
        open("/content/.rka_pip_ok", "w").close()
step("kod: " + sh(f"git -C {ROOT} log -1 --format='%h %s'")[:70])

# 2) GPU -> otomatik ayarlar
import torch
if not torch.cuda.is_available():
    raise RuntimeError("GPU yok: Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU seçin.")
GPU = torch.cuda.get_device_name(0)
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
BF16 = torch.cuda.is_bf16_supported()
PREC = "bf16-mixed" if BF16 else "16-mixed"
# measured/predicted step time at B=2 x E=32, T=4096..8192 (docs/research/gpu-efficiency.md, +-2x); refined below
SEC_PER_STEP = {"A100": 0.09, "H100": 0.06, "L4": 0.20, "A10": 0.11, "T4": 0.30, "V100": 0.15}
s_step = next((v for k, v in SEC_PER_STEP.items() if k in GPU), 0.25) * (1.4 if VARYANT.endswith("8192") else 1.0)
STEPS = int(ADIM) if ADIM > 0 else max(2000, int(SURE_SAAT * 3600 * 0.85 / s_step) // 1000 * 1000)
NCPU = multiprocessing.cpu_count()
WORKERS = max(1, min(6, NCPU - 2))
step(f"GPU: {GPU} ({GPU_GB:.0f} GB, {'bf16' if BF16 else 'fp16'}) · CPU {NCPU} → {PREC}, "
     f"{STEPS} adım (~{STEPS * s_step / 3600:.1f} sa), {WORKERS} veri yükleyici")

# 3) shard'ları yerel diske kopyala (yalnızca eksik/değişenler)
src = sorted(glob.glob(os.path.join(SHARDS_DRIVE, "**", "*.h5"), recursive=True))
if not src:
    raise RuntimeError(f"{SHARDS_DRIVE} altında .h5 yok")
dst_dir = os.path.join(LOCAL, "shards")
os.makedirs(dst_dir, exist_ok=True)
need = sum(os.path.getsize(p) for p in src)
free = shutil.disk_usage(LOCAL).free
step(f"{len(src)} shard, {need / 2**30:.1f} GB (yerel disk boş: {free / 2**30:.0f} GB)")
copied = 0
for i, p in enumerate(src):
    q = os.path.join(dst_dir, os.path.relpath(p, SHARDS_DRIVE).replace(os.sep, "__"))
    if not (os.path.exists(q) and os.path.getsize(q) == os.path.getsize(p)):
        if shutil.disk_usage(LOCAL).free < os.path.getsize(p) + 2 * 2**30:
            raise RuntimeError("Yerel disk doldu: daha az shard seçin ya da büyük diskli çalışma zamanı kullanın.")
        shutil.copyfile(p, q + ".part"); os.replace(q + ".part", q); copied += 1
    if (i + 1) % 20 == 0 or i + 1 == len(src):
        step(f"  kopyalandı {i + 1}/{len(src)} ({copied} yeni)")

# 4) eğitim (devam ettirilebilir): sweep -> OUT/<varyant>/s0, sonunda val/test/ood değerlendirmesi
os.makedirs(OUT, exist_ok=True)
run_dir = os.path.join(OUT, VARYANT, "s0")
cmd = [sys.executable, "-u", "-m", "rka_surrogate.sweep", "--sweep", f"{ROOT}/surrogate/configs/sweeps/prime_akim.yaml",
       "--only", VARYANT, "--shards", f"{dst_dir}/*.h5", "--out", OUT, "--device", "cuda",
       "--override", f"train.max_steps={STEPS}", f"train.precision={PREC}", f"data.num_workers={WORKERS}",
       f"data.cache_dir={LOCAL}/feature_cache_{VARYANT}"]
env = dict(os.environ, PYTHONPATH=f"{ROOT}/surrogate:{ROOT}/python", OMP_NUM_THREADS=str(max(1, NCPU // 2)))
log_path = os.path.join(LOCAL, f"train_{VARYANT}.log")
step(f"eğitim başlıyor → {run_dir}" + (" (son kayıttan devam)" if os.path.exists(os.path.join(run_dir, "last.ckpt")) else ""))
proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)

def fmt(h):
    keys = [("train/total_epoch", "train"), ("val/loss", "val"), ("val/coef_rel", "akım hatası"), ("val/rms_db", "σ dB")]
    return "  ".join(f"{n} {h[k]:.4g}" for k, n in keys if isinstance(h.get(k), (int, float)))

last = None
while proc.poll() is None:
    time.sleep(60)
    try:
        pj = json.load(open(os.path.join(run_dir, "progress.json")))
        h = (pj.get("history") or [{}])[-1]
        msg = f"adım {h.get('step', '?')}/{STEPS}  {fmt(h)}"
        if msg != last:
            step(msg); last = msg
    except Exception:
        pass
tail = open(log_path).read()[-3000:]
if proc.returncode:
    print(tail); raise RuntimeError(f"eğitim hata ile bitti (günlük: {log_path})")
print(tail[-1500:])
res = os.path.join(OUT, "results.md")
if os.path.exists(res):
    print(open(res).read())
shutil.copy2(log_path, os.path.join(run_dir, "train.log"))
step(f"bitti. Model: {run_dir}  → sunum arayüzünde otomatik görünür.")
'''


def main() -> None:
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"}, "accelerator": "GPU",
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
            {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
             "source": CELL.splitlines(keepends=True)},
        ],
    }
    out = Path(__file__).with_name("rka_egitim.ipynb")
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
