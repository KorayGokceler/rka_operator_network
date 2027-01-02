"""Writes notebooks/rka_sunum.ipynb: the whole UI (solver + backend + frontend + surrogate) from ONE Colab cell.

    python notebooks/make_sunum_notebook.py

This file is the source: edit INTRO / CELL here and regenerate (backend/tests/test_notebooks.py compares both).
"""
from __future__ import annotations

import json
from pathlib import Path

INTRO = """# RKA arayüzü — tek hücre (sunum)

**Çalışma zamanı → Tümünü çalıştır** (ya da aşağıdaki tek hücreyi çalıştırın). Hücre şunları yapar:

1. Google Drive'ı bağlar (izin penceresini onaylayın).
2. Depoyu indirir / günceller, gerekli paketleri kurar.
3. Çözücüyü ve arayüzü derler — sonuçlar Drive'da `rka/.cache` altında saklanır, ikinci açılışta derleme yapılmaz.
   Saklanan çözücü her açılışta küçük bir çözümle denenir; bu makinede çalışmazsa yeniden derlenir.
4. Arayüzü başlatır ve bağlantıyı yazar.

Arayüz yalnızca Drive'daki **`MyDrive/rka`** klasörünü (alt klasörleriyle) tarar: shard dosyalarını
`MyDrive/rka/shards` altına koyun; **Veri seti** sayfasında tek tabloda listelenirler ("Aç" ile doğrudan sonuçlara
gidilir). Okunan dosyaların özeti `rka/.cache/dataset_catalog.json` içinde saklanır, sonraki açılışlarda yalnızca yeni
dosyalar okunur. Eğitilmiş modeller `MyDrive/rka/models` (ve `rka` altında `config.json` + `*.ckpt` içeren her klasör)
altından bulunur; **Model eğitimi** sekmesinden başlatılan eğitimler de
`MyDrive/rka/models` altına yazılır. GPU'lu bir çalışma zamanı (L4/A100/T4) seçerseniz model tahmini GPU'da yapılır.

**GENEL_BAGLANTI** işaretlenirse bir Cloudflare tüneli açılır; tünelden gelen her istek anahtar ister
(Colab gizli değişkeni `RKA_TUNNEL_TOKEN`, yoksa her çalıştırmada yeni bir anahtar üretilir). Colab'ın kendi
bağlantısı yalnızca sizin Google hesabınızla açıldığı için anahtar istemez.

Depo herkese açıktır, GitHub anahtarı gerekmez. Depo yeniden gizlenirse hücre Colab gizli değişkeni `GITHUB_TOKEN` ile dener, yoksa sorar.

**OTOMATIK_DEVAM** işaretliyse yarıda kalan son eğitim kendiliğinden sürdürülür: Colab kapanırsa bu hücreyi yeniden çalıştırmak
yeter. Eğitim 15 dakikada bir Drive'a kaydedilir; hazırlıkta seçilen noktalar da `rka/.cache/train_features` altında
saklanır ve yeniden hesaplanmaz. Sizin durdurduğunuz ya da hatayla biten eğitim kendiliğinden başlamaz.

**HF_DOSYA** alanına bir dosya adı yazılırsa (ör. `uav2_egitim.h5`) hücre dosyayı Hugging Face'teki gizli deponuzdan (`rka-veri`) indirir. Token: Colab gizli değişkeni
`HF_TOKEN`, yoksa hücre sorar.

Hücreyi tekrar çalıştırmak güvenlidir: eski arayüz süreci durdurulup yenisi başlatılır.
"""

CELL = r'''#@title ▶ RKA arayüzünü başlat { display-mode: "form" }
BRANCH = "main"  #@param {type:"string"}
DRIVE_DATA = "/content/drive/MyDrive/rka"  #@param {type:"string"}
DRIVE_MODELS = "/content/drive/MyDrive/rka/models"  #@param {type:"string"}
GENEL_BAGLANTI = False  #@param {type:"boolean"}
HF_DOSYA = ""  #@param {type:"string"}
OTOMATIK_DEVAM = True  #@param {type:"boolean"}
REPO_URL = "https://github.com/koraygokceler/rka_operator_network.git"

import os, sys, subprocess, time, json, shutil, signal, urllib.request, multiprocessing
T_START = time.time()
IN_COLAB = "google.colab" in sys.modules
ROOT = "/content/rka_operator_network" if IN_COLAB else os.environ.get("RKA_ROOT", os.path.abspath(".."))
WORK = "/content/rka_work" if IN_COLAB else os.path.join(ROOT, "build", "nb_work")
NPROC = multiprocessing.cpu_count()
os.makedirs(WORK, exist_ok=True)

def sh(cmd, cwd=None, quiet=True, env=None):
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(p.stdout[-5000:]); raise RuntimeError(f"Komut başarısız ({p.returncode}): {cmd}")
    if not quiet and p.stdout.strip():
        print(p.stdout.strip()[-1500:])
    return p.stdout.strip()

def step(msg):
    print(f"[{time.time() - T_START:5.0f} s] {msg}", flush=True)

def github_env():
    """Public repository: no key. Only if it cannot be read without one (made private again): Colab secret
    GITHUB_TOKEN, else asked. Not printed, not stored."""
    plain = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if subprocess.run(["git", "ls-remote", "-q", REPO_URL, "HEAD"], env=plain, capture_output=True).returncode == 0:
        return plain
    import base64
    key = os.environ.get("GITHUB_TOKEN", "")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("GITHUB_TOKEN") or ""
        except Exception:
            pass
    if not key:
        from getpass import getpass
        key = getpass("GitHub okuma anahtarı (github_pat_…): ")
    basic = base64.b64encode(f"x-access-token:{key.strip()}".encode()).decode()
    return {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}"}

# 1) Drive
if IN_COLAB and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")
DRIVE_OK = os.path.isdir("/content/drive/MyDrive") if IN_COLAB else os.path.isdir(DRIVE_DATA)
if DRIVE_OK:
    os.makedirs(os.path.join(DRIVE_DATA, "shards"), exist_ok=True)
CACHE = os.path.join("/content/drive/MyDrive/rka" if (IN_COLAB and DRIVE_OK) else WORK, ".cache")
os.makedirs(CACHE, exist_ok=True)
if DRIVE_MODELS.strip():
    os.makedirs(DRIVE_MODELS.strip(), exist_ok=True)
step(f"Drive: {'bağlı' if DRIVE_OK else 'YOK (yerel klasörler kullanılacak)'}")

# 2) kod
if IN_COLAB:
    if not os.path.isdir(os.path.join(ROOT, ".git")):
        sh(f"git clone -q --depth 20 -b {BRANCH} {REPO_URL} {ROOT}", env=github_env())
    else:
        sh(f"git -C {ROOT} fetch -q --depth 20 origin {BRANCH} && git -C {ROOT} checkout -q -B {BRANCH} FETCH_HEAD "
           f"&& git -C {ROOT} reset -q --hard FETCH_HEAD", env=github_env())
COMMIT = sh(f"git -C {ROOT} log -1 --format='%h %s'")
step(f"kod: {BRANCH} @ {COMMIT[:80]}")

def tree_key(*paths):
    """Cache key: the git tree hash of the given paths (unchanged sources -> no rebuild)."""
    import hashlib
    trees = sh(f"git -C {ROOT} rev-parse " + " ".join(f"HEAD:{p}" for p in paths)).split()
    return trees[0][:24] if len(trees) == 1 else hashlib.sha1(" ".join(trees).encode()).hexdigest()[:24]

# 3) sistem paketleri + python paketleri (bir kez)
if IN_COLAB and not os.path.exists("/content/.rka_apt_ok"):
    sh("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cmake g++ libeigen3-dev "
       "libhdf5-dev nlohmann-json3-dev libglu1-mesa libxcursor1 libxft2 libxinerama1 > /dev/null")
    open("/content/.rka_apt_ok", "w").close()
    step("apt paketleri kuruldu")
pip_mark = os.path.join(WORK, f".pip_{tree_key('backend/requirements.txt', 'python', 'surrogate')}")
if not os.path.exists(pip_mark):
    # Colab's own torch satisfies surrogate/pyproject.toml and stays
    sh(f"{sys.executable} -m pip install -q -r {ROOT}/backend/requirements.txt -e {ROOT}/python -e {ROOT}/surrogate")
    open(pip_mark, "w").close()
    step("python paketleri kuruldu")

# 4) çözücü (Drive önbelleği)
def solver_error(path):
    """Tiny test solves on this machine: "" = works, else why not (other CPU, missing library, damaged copy)."""
    p = subprocess.run([sys.executable, "-c", "import sys; from backend.app.settings import check_solver; "
                        "print(check_solver(sys.argv[1]) or '')", path], cwd=ROOT, text=True, capture_output=True)
    return p.stdout.strip() if p.returncode == 0 else p.stderr.strip()[-500:]

def cpu_target():
    """(cache key part, cmake flags): one binary per instruction set level (Colab has CPUs with and without AVX-512),
    for a CPU without AVX2 one for exactly this CPU."""
    import hashlib, platform
    flags = set()
    if os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo"):
            if line.split(":")[0].strip().lower() in ("flags", "features"):
                flags = set(line.split(":", 1)[1].split()); break
    if platform.machine() == "x86_64" and {"avx2", "fma", "bmi1", "bmi2", "f16c", "movbe"} <= flags:
        v4 = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"} <= flags
        level = "x86-64-v4" if v4 else "x86-64-v3"
        return level, f"-DRKA_NATIVE=OFF -DRKA_ARCH={level}"
    return f"{platform.machine()}-{hashlib.sha1(' '.join(sorted(flags)).encode()).hexdigest()[:10]}", "-DRKA_NATIVE=ON"

RKA_SOLVE = os.environ.get("RKA_SOLVER_PATH", "")
if RKA_SOLVE:
    err = solver_error(RKA_SOLVE)
    if err:
        raise RuntimeError(f"RKA_SOLVER_PATH={RKA_SOLVE} kullanılamıyor: {err}")
else:
    cpu_key, cpu_flags = cpu_target()
    cached = os.path.join(CACHE, "solver", f"{tree_key('core', 'apps', 'CMakeLists.txt')}-{cpu_key}", "rka_solve")
    RKA_SOLVE = os.path.join(WORK, "rka_solve")          # runs from the local disk, not from Drive
    def install(src):
        shutil.copyfile(src, RKA_SOLVE + ".new"); os.chmod(RKA_SOLVE + ".new", 0o755)
        os.replace(RKA_SOLVE + ".new", RKA_SOLVE)
        return solver_error(RKA_SOLVE)
    err = install(cached) if os.path.exists(cached) else "önbellekte yok"
    if err:
        if os.path.exists(cached):
            step(f"önbellekteki çözücü kullanılamıyor ({err})")
        b = os.path.join(ROOT, "build", "colab")
        step(f"çözücü derleniyor ({cpu_key}, {NPROC} çekirdek, ilk seferde ~5-10 dk)…")
        sh(f"cmake -S {ROOT} -B {b} -DCMAKE_BUILD_TYPE=Release -DRKA_BUILD_TESTS=OFF {cpu_flags} > /dev/null")
        sh(f"cmake --build {b} -j{NPROC} --target rka_solve > /dev/null")
        err = install(os.path.join(b, "apps", "rka_solve", "rka_solve"))
        if err:
            raise RuntimeError(f"derlenen çözücü bu makinede çalışmıyor: {err}")
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        shutil.copyfile(RKA_SOLVE, cached + ".new"); os.replace(cached + ".new", cached)
step("çözücü hazır (deneme çözümü geçti)")

# 5) arayüz (Drive önbelleği)
dist_cache = os.path.join(CACHE, "frontend", tree_key("frontend"))
DIST = os.path.join(WORK, "dist")
if not os.path.exists(os.path.join(dist_cache, "index.html")):
    def node_major():
        try:
            return int(sh("node --version").lstrip("v").split(".")[0])
        except Exception:
            return 0
    if node_major() < 18:
        nd = os.path.join(WORK, "node")
        sh(f"mkdir -p {nd} && curl -fsSL https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz "
           f"| tar -xJ -C {nd} --strip-components=1")
        os.environ["PATH"] = f"{nd}/bin:" + os.environ["PATH"]
    step("arayüz derleniyor (ilk seferde ~2-3 dk)…")
    front = os.path.join(ROOT, "frontend")
    sh("npm ci --no-audit --no-fund --loglevel=error", cwd=front)
    sh("npm run build --silent", cwd=front)
    shutil.rmtree(dist_cache, ignore_errors=True)
    shutil.copytree(os.path.join(front, "dist"), dist_cache)
shutil.rmtree(DIST, ignore_errors=True)
shutil.copytree(dist_cache, DIST, ignore=shutil.ignore_patterns("*.gz"))   # local copy: fast static files
step("arayüz hazır")

# 5b) Hugging Face'teki gizli depodan (cluster/truba/send_hf.sh gönderir) bu makinenin diskine; sonra Drive'a yedek
LOCAL_DATA = "/content/data"
if IN_COLAB and HF_DOSYA.strip():
    sys.path.insert(0, f"{ROOT}/cluster/truba")
    src = os.path.join(LOCAL_DATA, HF_DOSYA.strip())
    if not os.path.exists(src):
        token = ""
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN") or ""
        except Exception:
            pass
        if not token:
            from getpass import getpass
            token = getpass("Hugging Face token (hf_…): ")
        try:
            import huggingface_hub   # noqa: F401
        except ImportError:
            sh("pip install -q huggingface_hub")
        from huggingface_hub import HfApi
        from hf_copy import download
        src = download(HF_DOSYA.strip(), LOCAL_DATA, api=HfApi(token=token.strip()),
                       say=lambda t: print("\r" + t.ljust(70), end="", flush=True))
        print()
    dst, size = os.path.join(DRIVE_DATA, os.path.basename(src)), os.path.getsize(src)
    step(f"dosya hazır: {src} ({size / 1e9:.1f} GB)")
    if DRIVE_OK and not os.path.exists(dst) and shutil.disk_usage("/content").free > 2 * size:
        subprocess.Popen(["nice", "-n", "19", "sh", "-c", 'cp "$1" "$2.part" && mv "$2.part" "$2"', "sh", src, dst],
                         start_new_session=True)
        step("Drive'a arka planda yedekleniyor (sonraki oturumlar için)")

# 6) backend (eskisini durdur, yenisini başlat)
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    GPU = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "yok"
except Exception:
    DEVICE, GPU = "cpu", "yok"
PORT = 8000
try:
    BACKEND.terminate(); BACKEND.wait(10)   # noqa: F821 (a previous run of this cell)
except Exception:
    pass
subprocess.run(f"fuser -k {PORT}/tcp", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
data_dirs = ":".join([DRIVE_DATA] * DRIVE_OK + [LOCAL_DATA] * os.path.isdir(LOCAL_DATA))
model_dirs = ":".join(dict.fromkeys(d for d in (DRIVE_MODELS.strip(), DRIVE_DATA if DRIVE_OK else "") if d))
env = dict(os.environ, PYTHONPATH=f"{ROOT}/python:{ROOT}:{ROOT}/surrogate", RKA_SOLVER_PATH=RKA_SOLVE,
           RKA_THREADS=str(NPROC), RKA_DATA_DIR=os.path.join(WORK, "backend_data"), RKA_FRONTEND_DIST=DIST,
           RKA_DATASET_DIRS=data_dirs, RKA_MODEL_DIRS=model_dirs, RKA_SURROGATE_DEVICE=DEVICE,
           RKA_CATALOG_CACHE=os.path.join(CACHE, "dataset_catalog.json"),
           RKA_FEATURE_KEEP_DIR=os.path.join(CACHE, "train_features"),   # outlives this machine: a restart skips it
           RKA_EXPORT_DIR=os.path.join(DRIVE_DATA if DRIVE_OK else WORK, "exports"))   # Demo "PNG → Drive"
TUNNEL_TOKEN = ""
if GENEL_BAGLANTI:   # tunnel requests need this key: Colab secret RKA_TUNNEL_TOKEN, else a new one each run
    import secrets
    try:
        from google.colab import userdata
        TUNNEL_TOKEN = (userdata.get("RKA_TUNNEL_TOKEN") or "").strip()
    except Exception:
        TUNNEL_TOKEN = ""
    TUNNEL_TOKEN = TUNNEL_TOKEN or secrets.token_urlsafe(24)
    env["RKA_TUNNEL_TOKEN"] = TUNNEL_TOKEN
    env["RKA_TRUST_LOCAL_PROXY"] = "1"   # the Colab port proxy (owner's Google login) needs no key, the tunnel does
LOG = os.path.join(WORK, "backend.log")
BACKEND = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1",
                            "--port", str(PORT)], cwd=ROOT, env=env, stdout=open(LOG, "w"),
                           stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(90):
    try:
        health = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=2)); break
    except Exception:
        if BACKEND.poll() is not None:
            break
        time.sleep(1)
else:
    health = None
if not health:
    print(open(LOG).read()[-4000:]); raise RuntimeError("arayüz sunucusu başlamadı (günlük yukarıda)")
step(f"sunucu hazır · model cihazı: {DEVICE} ({GPU})")
print(f"   veri klasörü : {data_dirs or '—'}  (alt klasörler otomatik taranır)")
print(f"   model klasörü: {model_dirs or '—'}")

# 7) bağlantı
if IN_COLAB:
    from google.colab import output
    from google.colab.output import eval_js
    URL = eval_js(f"google.colab.kernel.proxyPort({PORT})")
    print("\n👉 Arayüz (yeni sekmede açın):", URL, "\n")
    output.serve_kernel_port_as_window(PORT, path="/#/veri")
else:
    URL = f"http://localhost:{PORT}"
    print("Arayüz:", URL)

try:
    TUNNEL.terminate(); TUNNEL.wait(5)   # noqa: F821 (a previous run of this cell)
except Exception:
    pass
if GENEL_BAGLANTI:   # başka bir bilgisayardan / Claude'dan erişim için anahtarlı geçici adres (Cloudflare tüneli)
    import re
    CF = os.path.join(WORK, "cloudflared")
    if not os.path.exists(CF):
        sh(f"curl -fsSL -o {CF} https://github.com/cloudflare/cloudflared/releases/latest/download/"
           f"cloudflared-linux-amd64 && chmod +x {CF}")
    cf_log = os.path.join(WORK, "cloudflared.log")
    TUNNEL = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
                              stdout=open(cf_log, "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(cf_log).read())
        if m:
            PUBLIC_URL = m.group(0)
            print("🌐 Genel adres :", PUBLIC_URL)
            print("   tarayıcıda  :", f"{PUBLIC_URL}/?token={TUNNEL_TOKEN}")
            print("   anahtar     :", TUNNEL_TOKEN)
            print("   Claude için : adresi sohbete yazın; anahtarı sohbete değil, Claude'un açtığı güvenli forma girin.")
            break
        time.sleep(1)
    else:
        print(open(cf_log).read()[-2000:]); print("⚠️ tünel adresi alınamadı (günlük yukarıda)")
step("tamam")

# 8) eğitimi izle: hücre eğitim boyunca çalışır durumda kalır ve durumu yazar (durdurmak eğitimi durdurmaz); yarıda
#    kalan son eğitimi sürdürür. Kapanan makinenin eğitimi, dosyaları 10 dakika değişmeyince "yarıda kaldı" sayılır.
if IN_COLAB:
    print("Eğitim izleniyor. Bu hücreyi durdurmak izlemeyi kapatır, eğitimi kapatmaz.")
    idle, asked, told = time.time(), 0.0, ""
    try:
        while time.time() - idle < 3600:          # bir saat boyunca eğitim yoksa izleme biter
            try:
                base = f"http://127.0.0.1:{PORT}/api"
                runs = json.load(urllib.request.urlopen(f"{base}/training/runs", timeout=60))["runs"]
                mem = json.load(urllib.request.urlopen(f"{base}/system/usage", timeout=60))["memory"]
                act = [r for r in runs if r["status"] in ("starting", "staging", "preparing", "training", "evaluating", "stopping")]
                if OTOMATIK_DEVAM and not act and time.time() - asked > 60:
                    asked = time.time()
                    req = urllib.request.Request(f"{base}/training/resume_interrupted", data=b"", method="POST")
                    ans = json.load(urllib.request.urlopen(req, timeout=300))
                    say = {"resumed": "yarıda kalmıştı, sürdürülüyor", "no_gpu": "yarıda kalmış ama bu makinede GPU yok: GPU'lu çalışma zamanı seçin",
                           "no_progress": "yeniden başlatıldı ama ilerlemeden durdu: Model eğitimi sayfasındaki günlüğe bakın"}.get(ans["reason"])
                    if say and say != told:
                        told = say
                        print(f"\n▶ {ans['name']}: {say}")
                    if ans["resumed"]:
                        act = [ans["resumed"]]
                line = f"boş RAM {mem['available_bytes'] / 1e9:.0f} GB"
                if act:
                    idle, r = time.time(), act[0]
                    line = f"{r['name']}: {r['status']}, adım {r.get('step') or 0}/{r.get('total_steps') or '?'} · " + line
                else:
                    line = "çalışan eğitim yok · " + line
            except Exception as exc:
                line = f"sunucu yanıt vermiyor ({type(exc).__name__})"
            print("\r" + (time.strftime("%H:%M:%S ") + line).ljust(110), end="", flush=True)
            time.sleep(20)
        print("\nizleme bitti: bir saattir çalışan eğitim yok")
    except KeyboardInterrupt:
        print("\nizleme kapatıldı; eğitim varsa arka planda sürüyor")
'''


def notebook() -> dict:
    return {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"colab": {"provenance": [], "gpuType": "L4"}, "accelerator": "GPU",
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
            {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
             "source": CELL.splitlines(keepends=True)},
        ],
    }


def main() -> None:
    out = Path(__file__).with_name("rka_sunum.ipynb")
    out.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
