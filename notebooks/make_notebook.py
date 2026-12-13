"""Generates notebooks/rka_colab.ipynb."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# RKA Çözücü — Google Colab'da deneme

PEC hedefler için 3B tam dalga **RCS (Radar Kesit Alanı)** çözücüsü: RWG tabanlı **MoM**
(EFIE / MFIE / CFIE) + **MLFMA**, FastAPI backend ve web arayüzü.

**Nasıl kullanılır:** Hücreleri yukarıdan aşağıya sırayla çalıştırın (`Çalışma zamanı → Tümünü çalıştır`
de olur). İlk kurulum + derleme ücretsiz Colab'da ~4–6 dk sürer.

| Bölüm | Ne yapar | Süre (2 vCPU) |
|---|---|---|
| 1–5 | Ayarlar, repo, bağımlılıklar, C++ derleme, yardımcılar | 4–6 dk |
| 6 | Küçük küre (N ≈ 1 bin), yoğun MoM → Mie ile karşılaştırma | < 5 s |
| 7 | Büyük küre (N ≈ 43 bin), **MLFMA** → Mie ile karşılaştırma | ~15 s |
| 8 | **Web arayüzü** (Colab proxy bağlantısı) | ~2 dk (ilk sefer) |
| 9 | (İsteğe bağlı) herkese açık tünel — cloudflared | < 1 dk |
| 10 | **1 milyon bilinmeyen** MLFMA kabul testi | ~5–10 dk, ≥ 10 GB RAM |
| 11 | **Gerçek CAD:** Austin PRIME uçağı (IGES) → arayüzde çöz → ölçümle karşılaştır | yükleme ~1 dk, çözüm 10 dk–saatler |
| 12 | **Veri seti:** TRUBA shard'ındaki tasarımları (Drive'dan) arayüzde aç, isterseniz model tahminiyle yan yana | ~1 dk |

> Yalnızca veri setine bakacaksanız 1–5 (4. adım derleme; atlanamaz, backend çözücüyü bekler), **8** ve **12**'yi
> çalıştırmanız yeterli.

> İpucu: daha hızlı derleme ve 1M testi için `Çalışma zamanı → Çalışma zamanı türünü değiştir`'den
> yüksek RAM / daha çok çekirdekli bir CPU çalışma zamanı seçebilirsiniz. GPU gerekmez.
""")

md("## 1. Ayarlar ve makine bilgisi")
code(r'''
#@title Ayarlar { display-mode: "form" }
REPO_URL = "https://github.com/koraygokceler/rka_operator_network.git"  #@param {type:"string"}
BRANCH = "ui/dataset-import"  #@param {type:"string"}

import os, sys, subprocess, time, json, multiprocessing, shutil
IN_COLAB = "google.colab" in sys.modules
ROOT = "/content/rka_operator_network" if IN_COLAB else os.environ.get("RKA_ROOT", os.path.abspath(".."))
BUILD = os.path.join(ROOT, "build", "colab")
WORK = "/content/rka_work" if IN_COLAB else os.path.join(ROOT, "build", "nb_work")
NPROC = multiprocessing.cpu_count()

def mem_gb(key):
    for line in open("/proc/meminfo"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024**2
    return float("nan")

def sh(cmd, cwd=None, env=None, quiet=False):
    """Run a shell command; print the output tail if it fails."""
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(p.stdout[-6000:])
        raise RuntimeError(f"Komut başarısız ({p.returncode}): {cmd}")
    if not quiet and p.stdout.strip():
        print(p.stdout.strip()[-2000:])
    return time.time() - t0

print(f"Colab: {IN_COLAB} | CPU: {NPROC} | RAM: {mem_gb('MemTotal'):.1f} GB "
      f"(boş {mem_gb('MemAvailable'):.1f} GB) | Python {sys.version.split()[0]}")
print("ROOT =", ROOT)
''')

md("## 2. Repoyu indir")
code(r'''
if IN_COLAB:
    if not os.path.isdir(ROOT):
        sh(f"git clone --depth 1 -b {BRANCH} {REPO_URL} {ROOT}")
    else:
        sh(f"git -C {ROOT} pull --ff-only", quiet=True)
print(subprocess.run(["git", "-C", ROOT, "log", "--oneline", "-1"], text=True, capture_output=True).stdout)
''')

md("## 3. Bağımlılıklar (apt + pip)")
code(r'''
if IN_COLAB:
    dt = sh("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y "
            "cmake g++ libeigen3-dev libhdf5-dev nlohmann-json3-dev libgtest-dev libglu1-mesa "
            "libxcursor1 libxft2 libxinerama1 > /dev/null", quiet=True)
    print(f"apt: {dt:.0f} s")
    dt = sh(f"pip install -q -e {ROOT}/python fastapi 'uvicorn[standard]' python-multipart gmsh h5py",
            quiet=True)
    print(f"pip: {dt:.0f} s")

# make rka_py importable in this kernel without a restart
sys.path.insert(0, os.path.join(ROOT, "python"))
import rka_py.geometry, rka_py.analytic, rka_py.io
print("rka_py hazır")
''')

md("""## 4. C++ çözücüyü derle

`rka_solve` (komut satırı çözücü, backend bunu çalıştırır) ve `rka_mlfma_bench_scaling` (1M testi)
derlenir. 2 vCPU'da ~2–4 dk sürer.""")
code(r'''
t0 = time.time()
sh(f"cmake -S {ROOT} -B {BUILD} -DCMAKE_BUILD_TYPE=Release -DRKA_BUILD_TESTS=ON > /dev/null", quiet=True)
sh(f"cmake --build {BUILD} -j{NPROC} --target rka_solve rka_mlfma_bench_scaling 2>&1 | tail -n 3")
RKA_SOLVE = os.path.join(BUILD, "apps", "rka_solve", "rka_solve")
RKA_BENCH = os.path.join(BUILD, "core", "mlfma", "rka_mlfma_bench_scaling")
assert os.path.exists(RKA_SOLVE) and os.path.exists(RKA_BENCH)
print(f"Derleme tamam: {time.time()-t0:.0f} s")
print(subprocess.run([RKA_SOLVE, "--version"], text=True, capture_output=True).stdout)
''')

md("""## 5. Yardımcı fonksiyonlar

`run_job` bir geometri + ayar sözlüğünden `job.json` yazar, `rka_solve`'u çalıştırır, ilerleme
olaylarını (JSON Lines) özetler ve sonuç dosyasının yolunu döndürür.""")
code(r'''
import numpy as np
import matplotlib.pyplot as plt
from rka_py.geometry import generate, edge_length_for, load_mesh, mesh_stats
from rka_py.analytic import mie_pec_bistatic, mie_pec_monostatic, rcs_to_dbsm
from rka_py.io import ResultFile

os.makedirs(WORK, exist_ok=True)

def make_sphere(name, radius_m, freq_hz, epw=10):
    path = os.path.join(WORK, f"{name}.msh")
    generate("sphere", {"radius": radius_m}, edge_length_for(freq_hz, epw), path)
    v, t = load_mesh(path)
    st = mesh_stats(v, t)
    print(f"{name}: {st['n_triangles']} üçgen, N = {st['n_edges']} bilinmeyen, "
          f"maks. kenar = {st['max_edge_m']/(3e8/freq_hz):.3f} λ")
    return path

def run_job(name, mesh_path, config, threads=None):
    cfg = dict(config); cfg["mesh"] = {"file": mesh_path, "scale": 1.0}
    job = os.path.join(WORK, f"{name}.json"); out = os.path.join(WORK, f"{name}.h5")
    json.dump(cfg, open(job, "w"), indent=1)
    cmd = [RKA_SOLVE, "--config", job, "--output", out, "--threads", str(threads or NPROC)]
    t0 = time.time(); last = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            e = json.loads(line); ev = e["event"]
            if ev == "mesh":
                print(f"  ağ: N = {e['n_unknowns']}, kapalı = {e['closed']}")
            elif ev == "setup":
                print(f"  yöntem = {e['method']}, formülasyon = {e['formulation']}, "
                      f"seviye = {e['levels']}, bellek ≈ {e['memory_bytes']/1e6:.0f} MB")
            elif ev == "stage":
                print(f"  [{time.time()-t0:6.1f} s] {e['stage']}")
            elif ev == "excitation_done" and (time.time() - last > 2 or e["excitation"] + 1 == e["n_excitations"]):
                last = time.time()
                print(f"  uyarım {e['excitation']+1}/{e['n_excitations']}: {e['iterations']} iter, "
                      f"rezidü {e['residual']:.1e}")
            elif ev == "done":
                print(f"  bitti: {e['seconds']:.1f} s, tepe bellek {e['peak_memory_bytes']/1e9:.2f} GB")
            elif ev == "error":
                print("  HATA:", e["message"])
        err = p.stderr.read()
    if p.returncode != 0:
        print(err[-3000:]); raise RuntimeError(f"rka_solve çıkış kodu {p.returncode}")
    return out

def bistatic_cuts(h5):
    """E-plane (phi=0, sigma_theta_theta) and H-plane (phi=90, sigma_phi_theta) cuts for theta-pol."""
    with ResultFile(h5) as r:
        th, ph = r.obs_angles()
        s = r.sigma_m2()          # (Na, Np, No, 2)
        f = r.frequency_hz
    e = np.isclose(ph, 0); h = np.isclose(ph, 90)
    return f, th[e], s[0, 0, e, 0], th[h], s[0, 0, h, 1]

def plot_vs_mie(h5, radius_m, title):
    f, the, se, thh, sh_ = bistatic_cuts(h5)
    me = mie_pec_bistatic(radius_m, f, the, 0.0)["sigma_theta_theta"]
    mh = mie_pec_bistatic(radius_m, f, thh, 90.0)["sigma_phi_theta"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for a, th, s, m, lab in ((ax[0], the, se, me, "E-düzlemi (φ=0°), σθθ"),
                             (ax[1], thh, sh_, mh, "H-düzlemi (φ=90°), σφθ")):
        a.plot(th, rcs_to_dbsm(m), "k--", lw=1.5, label="Mie (analitik)")
        a.plot(th, rcs_to_dbsm(s), lw=1.2, label="RKA çözücü")
        a.set(xlabel="Gözlem açısı θ (°)", ylabel="RKA (dBsm)", title=lab); a.grid(alpha=.3); a.legend()
        ok = rcs_to_dbsm(m) > rcs_to_dbsm(m).max() - 30
        d = rcs_to_dbsm(s)[ok] - rcs_to_dbsm(m)[ok]
        print(f"{lab}: RMS fark {np.sqrt(np.mean(d**2)):.3f} dB, maks |fark| {np.abs(d).max():.3f} dB")
    fig.suptitle(title); plt.tight_layout(); plt.show()

BISTATIC = {
    "excitation": {"mode": "bistatic", "theta_deg": 0, "phi_deg": 0, "polarizations": ["theta"]},
    "observation": {"theta_deg": {"start": 0, "stop": 180, "step": 1}, "phi_deg": [0, 90]},
    "outputs": {"save_currents": "first"},
}
print("hazır")
''')

md("""## 6. Test 1 — Küçük küre, yoğun MoM (ka ≈ 3)

Yarıçap 0.15 m, 1 GHz (λ = 30 cm, ka ≈ 3.1), λ/10 ağ → N ≈ 1–2 bin. `method: auto` küçük
problemde yoğun MoM + LU seçer. Sonuç analitik Mie serisiyle karşılaştırılır (beklenen fark ≲ 0.3 dB).""")
code(r'''
m1 = make_sphere("sphere_ka3", 0.15, 1e9)
h1 = run_job("sphere_ka3", m1, {"frequency_hz": 1e9, **BISTATIC})
plot_vs_mie(h1, 0.15, "PEC küre, ka ≈ 3.1 — yoğun MoM (CFIE)")
''')

md("""## 7. Test 2 — Büyük küre, MLFMA (ka ≈ 20)

Yarıçap 0.32 m, 3 GHz (ka ≈ 20) → N ≈ 40–60 bin. N > 15 000 olduğu için `auto` → **MLFMA** +
GMRES + SAI ön koşullayıcı. Yoğun MoM bu boyutta ~40 GB bellek isterdi; MLFMA birkaç yüz MB ile çözer.""")
code(r'''
m2 = make_sphere("sphere_ka20", 0.32, 3e9)
h2 = run_job("sphere_ka20", m2, {"frequency_hz": 3e9, **BISTATIC})
plot_vs_mie(h2, 0.32, "PEC küre, ka ≈ 20 — MLFMA (CFIE)")
''')

md("Yüzey akımı |J| (ilk uyarım, θ = 0° geliş — dalga +z yönünden gelir):")
code(r'''
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
with ResultFile(h1) as r:
    v, t = r.mesh(); J = r.current_magnitude(0)
fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(projection="3d")
pc = Poly3DCollection(v[t], array=J, cmap="jet", edgecolor="none"); ax.add_collection3d(pc)
lim = np.abs(v).max(); ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim), xlabel="x", ylabel="y", zlabel="z")
ax.set_box_aspect((1, 1, 1)); fig.colorbar(pc, shrink=.6, label="|J| (A/m)"); ax.view_init(20, 35); plt.show()
''')

md("""## 8. Web arayüzü

Arayüzü derler, backend'i (FastAPI, port 8000) arka planda başlatır ve Colab'ın kendi proxy'si
üzerinden bir bağlantı verir. Bağlantı yalnızca **sizin Google hesabınızla** açılır.

Arayüzde: **Geometri** → şekil seç (ör. Küre), boyut ve frekans gir → *Oluştur* → **Analiz kurulumu**
→ frekans, açı taraması, polarizasyon → *Başlat* → **İşler**'de canlı ilerleme → **Sonuçlar**'da RKA
grafikleri, Mie karşılaştırması, yüzey akımı, 3B RKA deseni.""")
code(r'''
FRONT = os.path.join(ROOT, "frontend")
# Node.js >= 18 gerekli; yoksa/eskiyse indirilir
def node_major():
    try:
        return int(subprocess.run(["node", "--version"], text=True, capture_output=True).stdout.strip().lstrip("v").split(".")[0])
    except Exception:
        return 0
if node_major() < 18:
    nd = "/content/node" if IN_COLAB else os.path.join(WORK, "node")
    sh(f"mkdir -p {nd} && curl -fsSL https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz "
       f"| tar -xJ -C {nd} --strip-components=1", quiet=True)
    os.environ["PATH"] = f"{nd}/bin:" + os.environ["PATH"]
print("node", subprocess.run(["node", "--version"], text=True, capture_output=True).stdout.strip())

if not os.path.exists(os.path.join(FRONT, "dist", "index.html")):
    t0 = time.time()
    sh("npm ci --no-audit --no-fund --loglevel=error", cwd=FRONT, quiet=True)
    sh("npm run build --silent", cwd=FRONT, quiet=True)
    print(f"arayüz derlendi: {time.time()-t0:.0f} s")

# backend'i başlat (zaten çalışıyorsa önce durdur); 12. bölüm veri aktardıktan sonra bunu yeniden çağırır
DATA_DIR = os.path.join(WORK, "backend_data")
import urllib.request

def start_backend():
    global BACKEND
    try:
        BACKEND.terminate(); BACKEND.wait(5)
    except Exception:
        pass
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/python:{ROOT}", RKA_SOLVER_PATH=RKA_SOLVE,
               RKA_THREADS=str(NPROC), RKA_DATA_DIR=DATA_DIR, RKA_FRONTEND_DIST=os.path.join(FRONT, "dist"))
    log = open(os.path.join(WORK, "backend.log"), "w")
    BACKEND = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0",
                                "--port", "8000"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            return json.load(urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2))
        except Exception:
            time.sleep(1)
    print(open(os.path.join(WORK, "backend.log")).read()[-3000:]); raise RuntimeError("backend başlamadı")

print("backend:", start_backend())

if IN_COLAB:
    from google.colab.output import eval_js
    from google.colab import output
    url = eval_js("google.colab.kernel.proxyPort(8000)")
    print("\nArayüz bağlantısı (yeni sekmede açın):", url)
    output.serve_kernel_port_as_window(8000, path="/")
else:
    print("Arayüz: http://localhost:8000")
''')

md("""## 9. (İsteğe bağlı) Herkese açık tünel — cloudflared

Colab proxy bağlantısı açılmazsa ya da arayüzü başka bir cihazdan/kişiyle açmak isterseniz bunu
çalıştırın. **Dikkat:** verilen `trycloudflare.com` adresi linke sahip herkes tarafından açılabilir;
işiniz bitince hücreyi durdurun / çalışma zamanını kapatın.""")
code(r'''
CF = os.path.join(WORK, "cloudflared")
if not os.path.exists(CF):
    sh(f"curl -fsSL -o {CF} https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x {CF}", quiet=True)
cf_log = os.path.join(WORK, "cloudflared.log")
TUNNEL = subprocess.Popen([CF, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                          stdout=open(cf_log, "w"), stderr=subprocess.STDOUT)
import re
for _ in range(60):
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(cf_log).read())
    if m:
        print("Herkese açık arayüz adresi:", m.group(0)); break
    time.sleep(1)
else:
    print(open(cf_log).read()[-2000:])
''')

md("""## 10. 1 milyon bilinmeyen — MLFMA kabul testi

PEC küre, N = 1 004 670 (≈ 30 λ çap), CFIE, MLFMA (9 seviye), GMRES + SAI, tek geliş açısı.
Referans makinede (4 çekirdek): toplam 141 s, tepe bellek 7.2 GB, Mie'ye göre hata −0.19 dB.

- **≥ 10 GB boş RAM** gerekir (ücretsiz Colab ~12.7 GB: sığar ama sınırda; yüksek RAM önerilir).
- 2 vCPU'da yaklaşık 2–3 kat daha uzun sürer.
- Önce `FREQ = 82` (N ≈ 200 bin, ~1 dk) ile deneyebilirsiniz. `FREQ` ağın inceliği: N = 30·FREQ².""")
code(r'''
#@title 1M testi { display-mode: "form" }
FREQ = 183  #@param {type:"integer"}
RUN = True  #@param {type:"boolean"}
need = 7.5 * (30 * FREQ**2) / 1e6 + 0.5
print(f"N = {30*FREQ**2:,}  | tahmini tepe bellek ≈ {need:.1f} GB | boş RAM = {mem_gb('MemAvailable'):.1f} GB")
if RUN and os.environ.get("RKA_NB_SKIP_1M") != "1":
    if mem_gb("MemAvailable") < need + 1:
        print("UYARI: boş RAM yetersiz görünüyor — daha küçük FREQ deneyin veya yüksek RAM çalışma zamanı seçin.")
    with subprocess.Popen([RKA_BENCH, "--freq", str(FREQ), "--threads", str(NPROC)], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            print(line, end="")
''')

md(r"""## 11. Gerçek CAD modeli: Austin PRIME uçağı (ölçüm verisiyle karşılaştırma)

[Austin RCS Benchmark Suite](https://github.com/UTAustinCEMGroup/AustinCEMBenchmarks)'in **kapalı kanallı PRIME
uçağı** (IGES CAD modeli). Gerçekte 9.1875 inçlik (23.3 cm) bir ölçek modeli olarak üretilip yansımasız odada
ölçülmüş; ölçüm verisi 2.58 / 5.12 / 7.0 / 10.25 GHz'te mevcut.

1. Aşağıdaki hücre IGES dosyasını indirir, ölçek modeli boyutuna küçülterek (ölçek ≈ 0.0155) seçilen frekansta
   λ/EPW kenarlı ağ ile **backend'e yükler** (CAD onarımı otomatik, ~1 dk). Geometri arayüzde **Geometri**
   listesinde görünür.
2. Arayüzde **Analiz kurulumu**: bu geometriyi seçin → frekans aynı değer → mod *Monostatik* →
   θ = **90** (tek değer) → φ = **0 → 180, adım 0.5** (hızlı deneme için adım 2) → polarizasyon **θ ve φ** →
   *Başlat*. N ≲ 20 bin ise *Yöntem: MoM* seçmek (tek LU ile tüm açılar) en hızlısıdır.
3. İş bitince ikinci hücre sonucu Austin **ölçümü** ve **referans simülasyonu** ile karşılaştırır
   (VV = σθθ, HH = σφφ; Austin'in −80 dB eşikli ortalama hata ölçütü).

> 10.25 GHz'te N ≈ 70 bin olur (MLFMA, 722 çözüm → ücretsiz Colab'da saatler). İlk deneme için 2.58 veya
> 5.12 GHz önerilir.""")
code(r'''
#@title PRIME uçağını indir ve backend'e yükle { display-mode: "form" }
FREQ_GHZ = 5.12  #@param [2.58, 5.12, 7.0, 10.25] {type:"raw"}
EPW = 10  #@param {type:"integer"}
import io, urllib.request, urllib.parse, zipfile, glob, requests
AUSTIN = "https://raw.githubusercontent.com/UTAustinCEMGroup/AustinCEMBenchmarks/master/Austin-RCS-Benchmarks/"
PRIME_DIR = os.path.join(WORK, "prime"); os.makedirs(PRIME_DIR, exist_ok=True)
def fetch_zip(rel, dest):
    url = AUSTIN + urllib.parse.quote(rel)
    data = urllib.request.urlopen(url, timeout=300).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
if not glob.glob(PRIME_DIR + "/*.igs"):
    fetch_zip("Problem IV-PRIME Aircrafts/Models/Closed-Duct_PRIME_s7 .igs Model.zip", PRIME_DIR)
if not glob.glob(PRIME_DIR + "/ref/*.txt"):
    fetch_zip("Problem IV-PRIME Aircrafts/Problem Set IVA-PEC Closed-Duct PRIME Aircrafts/IVA-Reference Data.zip",
              PRIME_DIR + "/ref")
IGS = glob.glob(PRIME_DIR + "/*.igs")[0]
L_FULL, L_MODEL = 15.0565, 9.1875 * 0.0254        # tam ölçek uzunluk (m), ölçülen model uzunluğu (m)
SCALE = L_MODEL / L_FULL
lam = 299792458.0 / (FREQ_GHZ * 1e9)
edge = lam / EPW
API = "http://127.0.0.1:8000/api"
print(f"ölçek = {SCALE:.5f}, λ = {lam*1e3:.1f} mm, hedef kenar = {edge*1e3:.2f} mm — yükleniyor (CAD onarımı ~1 dk)...")
with open(IGS, "rb") as fh:
    r = requests.post(API + "/geometries/upload", files={"file": (os.path.basename(IGS), fh)},
                      data={"scale": str(SCALE), "edge_length_m": str(edge),
                            "name": f"PRIME kapalı kanal ({FREQ_GHZ} GHz ağı)", "wait": "true"}, timeout=1800)
r.raise_for_status(); PRIME_GEO = r.json()
print(f"geometri {PRIME_GEO['id']}: {PRIME_GEO['n_triangles']} üçgen, N = {PRIME_GEO['n_edges']}, "
      f"kapalı = {PRIME_GEO['closed']}")
for w in (PRIME_GEO.get("cad_report") or {}).get("warnings", []):
    print("  •", w)
print("\nŞimdi arayüzde 'Analiz kurulumu' → bu geometri → f =", FREQ_GHZ, "GHz, θ = 90, φ 0–180 adım 0.5, θ+φ polarizasyon.")
''')
code(r'''
#@title Sonucu Austin ölçümü ve referansıyla karşılaştır { display-mode: "form" }
jobs = [j for j in requests.get(API + "/jobs").json()
        if j["geometry_id"] == PRIME_GEO["id"] and j["status"] == "completed"]
assert jobs, "Bu geometri için tamamlanmış iş yok — önce arayüzden analizi çalıştırın."
job = jobs[0]                                  # en yeni
f_job = job["config"]["frequency_hz"]
res = requests.get(API + f"/jobs/{job['id']}/results/rcs/all").json()
phi = np.array(res["phi_deg"]); series = res["series"]

def load_austin(kind, pol):
    """Austin files: freq theta phi rcs_dB. Picks the file whose frequency matches the job (±1%)."""
    for f in sorted(glob.glob(f"{PRIME_DIR}/ref/{kind}*.{pol}.txt")):
        d = np.loadtxt(f)
        if abs(d[0, 0] - f_job) / f_job < 0.01:
            return d[:, 2], d[:, 3], os.path.basename(f)
    return None

def austin_error(phi_s, s_db, phi_r, r_db):
    """Austin avg. error: both thresholded at max(ref) - 80 dB, mean |difference| on the reference grid."""
    s = np.interp(phi_r, phi_s, s_db); th = r_db.max() - 80
    return np.mean(np.abs(np.maximum(s, th) - np.maximum(r_db, th)))

fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
for a, (key, pol, lab) in zip(ax, (("theta_theta", "V", "VV (σθθ)"), ("phi_phi", "H", "HH (σφφ)"))):
    s_db = np.array(series[key]["sigma_dbsm"])
    a.plot(phi, s_db, lw=1.4, label="RKA çözücü", zorder=3)
    for kind, style in (("ref_rcs", "k--"), ("meas.m1_rcs", "r:")):
        got = load_austin(kind, pol)
        if got:
            p, d, fname = got
            a.plot(p, d, style, lw=1.1, label=("Austin referans (ARCHIE-AIM)" if kind == "ref_rcs" else "Ölçüm"))
            print(f"{lab} vs {fname}: Austin ort. hata = {austin_error(phi, s_db, p, d):.2f} dB")
    a.set(ylabel="RKA (dBsm)", title=f"PRIME kapalı kanal, {f_job/1e9:.2f} GHz — {lab}"); a.grid(alpha=.3); a.legend()
ax[1].set_xlabel("Gelme açısı φ (°)  [θ = 90°]"); plt.tight_layout(); plt.show()
''')

md(r"""## 12. Veri seti: TRUBA'da üretilen tasarımları arayüzde aç

TRUBA'nın ürettiği shard dosyalarındaki (`shard_*.h5`) tasarımları arayüze **bitmiş iş** olarak ekler: Sonuçlar
sayfasında RKA eğrileri (362 uyarım, θ = 90°, φ 0–180°), **yüzey akımı** (RWG katsayısı saklanan uyarımlar: φ her
10°'de bir) ve iterasyon sayıları görünür. Her tasarım ayrıca **Geometri** listesine çözülen ağıyla eklenir.

1. Shard'ı Drive'a koyun (ör. `MyDrive/rka/shards/shard_00002_p0.h5`; tek dosya ~90 MB, içinde 1 tasarım) ya da
   `UPLOAD` kutusunu işaretleyip bilgisayarınızdan yükleyin.
2. İlk çalıştırmada `DESIGNS` boş bırakın: dosyadaki tasarımlar listelenir. Sonra kimlik (ör. `d000008`) ve
   frekans indekslerini (0 = 10 GHz … 8 = 15 GHz, adım 0.625 GHz) yazıp yeniden çalıştırın.
3. İsteğe bağlı `MODEL_RUN`: eğitilmiş bir surrogate çalıştırmasının klasörü (ör. Drive'daki
   `sweeps/arch_v1/anchor_Tall/s0`). Verilirse modelin aynı tasarım için tahmini ikinci bir iş olarak eklenir;
   arayüzde ikisini sırayla seçip karşılaştırabilirsiniz. Model kodu `SURROGATE_BRANCH` dalından alınır (modeli
   eğiten dal olmalı).
4. Hücre backend'i yeniden başlatır; 8. bölümdeki arayüz bağlantısını yenileyin (veya aşağıda verilen yeni bağlantıyı
   açın) → **Sonuçlar** → listeden iş.""")
code(r'''
#@title Shard'dan tasarım aktar { display-mode: "form" }
SHARDS = "/content/drive/MyDrive/rka/shards/*.h5"  #@param {type:"string"}
UPLOAD = False  #@param {type:"boolean"}
DESIGNS = ""  #@param {type:"string"}
FREQS = "0 4 8"  #@param {type:"string"}
MODEL_RUN = ""  #@param {type:"string"}
SURROGATE_BRANCH = "surrogate/xattn-decoder"  #@param {type:"string"}
if UPLOAD and IN_COLAB:
    from google.colab import files
    up_dir = os.path.join(WORK, "uploaded_shards"); os.makedirs(up_dir, exist_ok=True)
    for name, data in files.upload().items():
        open(os.path.join(up_dir, name), "wb").write(data)
    SHARDS = os.path.join(up_dir, "*.h5")
elif SHARDS.startswith("/content/drive") and IN_COLAB and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")
import glob as _glob
found = sorted(_glob.glob(SHARDS))
assert found, f"Shard bulunamadı: {SHARDS}"
print(f"{len(found)} shard dosyası: {', '.join(os.path.basename(f) for f in found[:5])}{' ...' if len(found) > 5 else ''}")
imp = [sys.executable, "-m", "backend.import_shard", SHARDS]
# the model code of a trained run lives on the surrogate branch: checked out next to the repo when MODEL_RUN is set
SRC = os.path.join(os.path.dirname(ROOT), "rka_surrogate_src")
ienv = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/python:{SRC}/surrogate", RKA_DATA_DIR=DATA_DIR)
if not DESIGNS.strip():
    print(subprocess.run(imp + ["--list"], cwd=ROOT, env=ienv, text=True, capture_output=True).stdout[-6000:])
    print("Bir tasarım kimliğini DESIGNS kutusuna yazıp hücreyi yeniden çalıştırın.")
else:
    args = imp + ["--designs", *DESIGNS.split()]
    if FREQS.strip():
        args += ["--freqs", *FREQS.split()]
    if MODEL_RUN.strip():
        if not os.path.isdir(SRC):
            sh(f"git -C {ROOT} fetch -q --depth 1 origin {SURROGATE_BRANCH} && "
               f"git -C {ROOT} worktree add -q --detach {SRC} FETCH_HEAD", quiet=True)
            sh(f"pip install -q -e {SRC}/surrogate", quiet=True)         # PyTorch Colab'da hazır
        args += ["--model", MODEL_RUN.strip()]
    p = subprocess.run(args, cwd=ROOT, env=ienv, text=True, capture_output=True)
    print(p.stdout[-4000:])
    if p.returncode != 0:
        print(p.stderr[-4000:]); raise RuntimeError("aktarım başarısız")
    print("backend yeniden başlatılıyor:", start_backend())
    if IN_COLAB:
        print("Arayüz:", eval_js("google.colab.kernel.proxyPort(8000)"), " → Sonuçlar")
''')

md("""## Notlar

- Sonuç dosyaları (`.h5`) `rka_work/` altında; `ResultFile` ile okunabilir veya arayüzden indirilebilir.
- Çalışma zamanı kapanınca her şey silinir; yeniden açınca hücreleri baştan çalıştırın.
- Sorun olursa: backend günlüğü `rka_work/backend.log`; çözücü hata mesajları hücre çıktısında.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": [], "toc_visible": True},
})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
