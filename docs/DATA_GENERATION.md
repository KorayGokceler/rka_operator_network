# Veri üretimi: PRIME morphing ailesi → `rka_solve` → HDF5 shard'ları (TRUBA)

Faz 1 (docs/arsiv/NEURAL_OPERATOR_PLAN.md §3). Bu belge uçtan uca akışı anlatır: **plan → TRUBA koşusu → toplama → Google
Drive'a kopyalama → Colab'da eğitim**; komutlar, bütçe, sorun giderme. Kod: `python/rka_py/geometry/morph.py`,
`python/rka_py/datagen/`, `cluster/truba/`. Shard biçimi: [`docs/contracts/surrogate_dataset.md`](contracts/surrogate_dataset.md).

```
Austin PRIME IGES (indirilir, repoda YOK)
   └─ base mesh (sabit, tek ağ: λ/10 @ en yüksek frekans) ──┐
manifest (Sobol tasarımları, bölünme, uyarım alt kümeleri) ─┤   python -m rka_py.datagen plan
                                                            ▼
   TRUBA dizi işi: görev = N tasarım → morph → rka_solve (frekans başına bir koşu) → shard_XXXXX.h5
                                                            ▼   collect.sh  (30 günlük scratch silmesine karşı)
   $HOME/rka_surrogate_backup/<TAG>/shards   ──export──►  drive_shards/ (ince kopya, ≲15 GB)  ──► Google Drive ──► Colab
```

## 1. Geometri ailesi: PRIME morphing

Temel model: Austin PRIME, **kapalı kanal**, IGES, tam ölçek 15.0565 m; ölçek modeli (ölçülen L = 9.1875 in) için
ölçek **0.0155** (gövde 0.233 m, kanat açıklığı 0.229 m). `import_cad` kapalı ve dışa yönelik bir ağ verir. IGES dosyası
UT Austin CEM grubunundur (telif notuyla yeniden dağıtım serbest); repoya konmaz, işlem hattı
`raw.githubusercontent.com/UTAustinCEMGroup/AustinCEMBenchmarks/...Closed-Duct_PRIME_s7 .igs Model.zip` adresinden
indirir (`rka_py.datagen.basemesh.ensure_cad`, boşluklar URL-kodlu). Bilgisayarınızdan `scp` ile
`$DATA_ROOT/cache/Closed-Duct_PRIME_model_s7.igs` koymak da yeterlidir (TRUBA hesaplama düğümlerinde internet olmayabilir).

**Sabit ağ**: tüm tasarımlar ve frekanslar aynı üçgen bağlantısını ve RWG numaralamasını paylaşır. Taban ağ
sırasıyla (i) onarılmış BREP'ten `remesh_cad`, (ii) dört küçük kanal deliği kapalı değilse `repair_mesh` ile
kapatılır (ince ağlarda deliğin çevresi `max(8·kenar, %5·D)` sınırını aştığı için `datagen.basemesh` limiti yükseltir),
(iii) λ_üst/8'den uzun kenarlar uyumlu (conforming) ortanokta bölmesiyle kesilir (`geometry/meshops.py`). Sonuç:

| profil | ağ kenarı | taban ağ N (RWG) | üçgen |
|---|---|---|---|
| pilot | 6 mm (λ/10 @ 5 GHz) | **17 796** | 11 864 |
| large | 2 mm (λ/10 @ 15 GHz) | **66 513** | 44 342 |

> **Önemli not (large N).** İstenen "λ/10 @ 15 GHz → N ≈ 155 bin" bu CAD/Gmsh ağlayıcısıyla **N = 66.5 bin** veriyor:
> Gmsh yüzeyi hedef kenara göre değil ortalama ~0.7×hedef kenarla (ortalama kenar 1.4 mm, en uzun 2.45 mm) ve CAD
> özelliklerine göre ağlıyor. N ≈ 155 bin için ağ kenarı ≈ 1.25 mm (λ/16) gerekir:
> `--mesh-edge-mm 1.25` (taban ağ yeniden üretilir, manifest aynı kalır, ama **TAG değişmeli**). Aşağıdaki bütçe
> tablosu iki N için de verilmiştir. Karar sahibe ait; varsayılan istenen spesifikasyona (λ/10, 15 GHz) uyar.

### Bölge ayrımı (otomatik) ve 5 parametre

`morph.find_landmarks` yalnız koordinatlardan şunları bulur (gövde ekseni x: burun x_min'de, y açıklık, z yukarı):
**kanat** (dış %40 açıklık yalnız kanattır → düzlem z_w, kanat kökü y_root = gövde yarı genişliği, planform LE(|y|),
TE(|y|) doğruları: PRIME'da LE ok açısı ≈ 10°), **dikey kuyruklar** (PRIME'da çift, dışa yatık V-kuyruk: üst-dış
köşelerden plaka doğrusu; dikeyden yatıklık ≈ 49°, kök noktası ve plaka boyu), **burun** (yanal genişliğin sıçradığı
kanal ağzı istasyonu x_c ≈ 81.6 mm = 0.35 L), **gövde** (kalan). PRIME'da yatay kuyruk **yoktur** (tespit edilmez,
tasarımda parametresi yok). Bölge ağırlıkları yumuşaktır (C¹ `smoothstep`); renkli görüntü: `docs/img/morph/regions.png`.

Her parametre bir **yumuşak yer değiştirme alanıdır**; alan, bölgenin gövdeyle birleştiği yerden uzaklıkla orantılıdır
(C¹ `ramp`, kök çizgisi etrafında dönme, `x−x_c` ile orantılı burun uzaması), bu yüzden **dikiş yoktur** ve kesme gerekmez.
Beş alan toplanır (sıra bağımsız); sıfır parametre **tam kimlik**. Yalnız köşe konumları değişir → topoloji aynı.

| parametre | aralık | etki | aralığın gerekçesi |
|---|---|---|---|
| `sweep_deg` | −8 … +8° | kanat ön kenar ok açısı değişimi; arka kenar bunun %35'i kadar izler | PRIME'da LE oku ≈ 10° → aile ≈ 2–18°; uç kord pozitif kalır (kök→uç LE kayması ≤ 12 mm, uç kordu ≈ 27 mm) |
| `span_scale` | ±%12 | kök ötesi yarı açıklık ölçeği | ±%12'de en uzun kenar λ/8'in ≲ %10 üstünde; kanat alanı ≈ ±%1.2 hacim |
| `tail_cant_deg` | −10 … +10° | V-kuyruk, kök çizgisi etrafında dönme (+: dışa yatma) | taban yatıklığı ≈ 49°; ±10°'de kuyruk–gövde / kuyruk–kuyruk temas yok |
| `nose_scale` | ±%15 | burun uzunluğu (x < x_c); gövdenin geri kalanı kaymaz | kanal ağzına (x_c) kadar; %15'te hacim ±%2.3 |
| `fuse_width_scale` | ±%10 | gövde yanal ölçeği; kanat ve kuyruklar rijit kayar | ±%10'da hacim ±%8.9, üçgen kalitesi tabana yakın |

Aralıklar fiziksel etkiyle (birkaç derecelik ok/yatıklık değişimi aynasal ve kenar-kırınım loblarını azimutta birkaç
derece oynatır) ve geçerlilik denetimleriyle (aşağıda) birlikte seçilmiştir. OOD kümesi bu aralıkların **%15 dışına** taşar.

### Geçerlilik denetimleri (`geometry/meshcheck.py`)

Her tasarım için: topoloji değişmedi, kapalı/manifold, tutarlı + dışa yönelik normaller (hacim > 0), **kendini kesme yok**
(üçgen–üçgen kesişim testi: AABB üzerinde düzgün ızgara + kenar-üçgen delme (Möller–Trumbore), komşu üçgenler hariç;
44 bin üçgende ≈ 1–2 s, 135 bin üçgende ≈ 4 s), üçgen kalitesi (en küçük açı, en-boy oranı; CAD tabanının kendi sliver'larına göre göreli), hacim
değişimi, **en uzun kenar ≤ λ_min/8** (aşılırsa *uyarı*, λ/6'yı aşarsa ret; taban ağ zaten ≤ λ/8). Kendini kesme sayısı
tabandakinden fazla olursa tasarım **geçersiz** sayılır; `plan` geçersiz noktaları Sobol dizisinden atlar, `run` geçersizi
`status = "failed"` olarak kaydeder.

**Sonuçlar** (taban ve 5 parametrenin her biri lo/hi, 10 uç tasarım; hem pilot hem large ağı): hepsi **geçerli**, kendini
kesme **0**, kapalı, hacim değişimi ≤ %8.9. Uyarılar: `sweep_deg_lo` (en uzun kenar 0.147 λ), `span_scale_hi` (0.134),
`nose_scale_hi` (0.138–0.140), `fuse_width_scale_hi` (0.129–0.133) λ/8=0.125'i aşar ama λ/6=0.167'nin altında. Manifest'teki 240
(large) ve 330 (pilot) tasarımın hepsi doğrulanmıştır (OOD dahil; reddedilen 0).

Görüntüler (3 görünüş: üst/yan/ön; gri = taban, kırmızı = tasarım): `docs/img/morph/`
`regions.png`, `baseline.png`, `sweep_deg_lo.png`, `sweep_deg_hi.png`, `span_scale_lo.png`, `span_scale_hi.png`,
`tail_cant_deg_lo.png`, `tail_cant_deg_hi.png`, `nose_scale_lo.png`, `nose_scale_hi.png`, `fuse_width_scale_lo.png`,
`fuse_width_scale_hi.png` (12 dosya). Yeniden üretmek: `python -m rka_py.datagen render --profile pilot --out-dir docs/img/morph`.

## 2. Profiller (`python/rka_py/datagen/profiles.py`)

Profil manifest'in ve her shard'ın içine tam olarak yazılır.

| | `pilot` (yöntem geliştirme) | `large` (MLFMA'nın yerini alacak rejim) |
|---|---|---|
| bant (ölçek modeli) | 2.5–5 GHz, 5 frekans (2.5, 3.125, 3.75, 4.375, 5.0) | **10.0–15.0 GHz, 9 frekans (adım 0.625)** = tam ölçekte 155–232 MHz |
| ağ | 6 mm (λ/10 @ 5 GHz), N = 17 796 | **2 mm (λ/10 @ 15 GHz), N = 66 513** (bkz. not) |
| yöntem / çözücü | `mom` + `direct` (tek LU, tüm uyarımlar) | `mlfma` + `gmres` (restart 50, tol 1e-3, önkoşul `auto` = SAI), `digits 3` |
| uyarım | θ = 90°, φ 0–180° adım 1° (181) × {θ, φ} = **362** | aynı: **362 / frekans**, her biri ayrı GMRES çözümü |
| RWG katsayıları | her 10. uyarım (37), her frekans | **her 20. uyarım (19)**, 9 frekansın tümünde |
| geometri | 330 = 210 train + 45 val + 45 test + 30 OOD | **240 = 200 train havuzu + 20 test + 20 OOD** |
| TRUBA görevi | 20 çekirdek, 4 tasarım, 6 saat | 20 çekirdek, 4 tasarım, 24 saat, 24 GB |

*Katsayı seçimi notu:* "her k-inci uyarım" düz adımla (e = 20·j) uygulanırsa e hep çift olur ve **yalnız θ polarizasyonu**
saklanır (pol = e % 2). Bu yüzden k, polarizasyon sayısının katıysa polarizasyon dönüşümlü seçilir
(e_j = k·j + j % 2: φ her 10°'de düzenli, iki polarizasyon da var; large'da 19 uyarım: 0, 21, 40, 61, …, 360).
`Profile.coeff_excitations()`.

**Örnekleme** (`datagen/sampling.py`): `scipy.stats.qmc.Sobol` (karıştırılmış, sabit tohum). Havuz (train/val) tohum `seed`,
**test** AYRI bir Sobol dizisi (`test_seed = seed+1000`, aralık içi), **OOD** aralığın her yönde %15 genişletilmiş kutusundan,
orijinal kutunun **dışında** kalan noktalar (bir veya birkaç sınırın %15'e kadar ötesi). Kimlikler `d000000…` havuz, test, OOD sırasıyla.
Depodaki manifest: `cluster/truba/manifests/large_v1.json` (tohum 20261). `pilot` profilininki `plan` ile üretilir (tohum 20260).
`train/val` bölünmesi havuz içinde tohumlu permütasyonla tasarım bazındadır.

**Tasarım başına uyarım/frekans alt kümeleri** (başarı ölçütü: tam MLFMA maliyeti T'nin *bir kesri* ile eğit, gerisini tahmin et):
`plan --frac-exc 0.25 --frac-freq 1.0 --n-test-full 20` train/val tasarımlarına rastgele (tasarım başına tohumlu) uyarım/frekans alt
kümeleri verir; **test ve OOD tasarımları her zaman tam** simüle edilir (ayrı maliyet olarak raporlanır). Alt küme `rka_solve`'a açık
φ listesiyle verilir. **MLFMA'da her uyarım ayrı GMRES olduğu için alt küme gerçek zaman kazandırır; MoM'da (pilot) LU paylaşıldığı
için kazanç küçüktür** (tek koşu φ×pol "zarfını" hesaplar ve hepsini etiketler). Shard'da `label_mask` (Nf, Na·Np), tam boyutlu σ/F
dizilerinde simüle edilmeyenler **NaN**.

## 3. Komutlar (yerel veya imajın içinde)

```bash
export RKA_SOLVER_PATH=/yol/rka_solve            # imajda /opt/rka/bin/rka_solve
export RKA_DATAGEN_CACHE=$PWD/datagen_cache      # IGES, onarılmış BREP, taban ağ burada

python -m rka_py.datagen base   --profile large                  # taban ağı üret / önbelleğe al (~25 s ilk kez)
python -m rka_py.datagen plan   --profile large --out manifest.json --seed 20261
         [--n-train 200 --n-val 0 --n-test 20 --n-ood 20 --frac-exc 0.25 --frac-freq 1 --n-test-full 20 --no-validate]
python -m rka_py.datagen run    --manifest manifest.json --start 0 --count 4 --out shards/shard_00000.h5 --threads 20
         [--time-budget-h 23.5] [--selection sel.json --round 1] [--designs d000012,d000013] [--keep-work]
python -m rka_py.datagen inspect shards/*.h5 --manifest manifest.json   # sayılar, başarısızlar, süre/yineleme/bellek istatistiği
python -m rka_py.datagen merge  --out all.h5 shards/*.h5                 # turları birleştirilmiş tek shard
python -m rka_py.datagen export --out drive_shards/ shards/*.h5          # Drive/Colab için ince kopya (bkz. §6)
python -m rka_py.datagen budget --profile large [--n-unknowns 155000 --iter-factor 3.5]
python -m rka_py.datagen render --profile pilot --out-dir docs/img/morph
python -m rka_py.datagen.baseline --freq-ghz 5.12 --out baseline_5p12    # Austin ölçümüyle karşılaştırma (§8)
```

`run` **kaldığı yerden devam eder**: shard append-only; tamamlanmış tasarım atlanır, yarım yazılmış grup yeniden yazılır; bir
tasarımın **bitmiş frekans koşuları** çalışma dizininde (`work/<id>/f<k>_<hash>.h5` + `.json`) kalır ve aynı komut yeniden
çalıştırılınca atlanır (frekans düzeyinde devam). Hata → `status = "failed"` + neden (geçersiz geometri, çözücü hatası, zaman aşımı);
tasarım başına zaman sınırı `design_timeout_s`, koşu başına `solve_timeout_s`, yeniden deneme `retries` (zaman aşımı yeniden denenmez).
`--time-budget-h` dolunca yeni koşu başlatılmaz (tamamlanamayacak koşu da başlatılmaz), tasarım *pending* kalır, çıkış kodu **75**.

**Seçim turları** (aktif öğrenme): `run --selection sel.json --round R`, `[{design_id, frequency_index, excitation_indices}, …]` listesini
(surrogate'ın `rka_surrogate.acquire` çıktısı) yeni shard'lara yazar; bir tasarım birden çok shard'da olabilir, okuyucular **tasarım
kimliğine göre birleştirir** (kural: kontrat belgesinde; `ShardSet` referans gerçekleme: sonraki tur kazanır, katsayılar birleşir).
TRUBA'da: `bash cluster/truba/submit_datagen.sh select sel.json 1`.

## 4. Shard biçimi (özet)

Kontrat: [`contracts/surrogate_dataset.md`](contracts/surrogate_dataset.md) (bu çalışmada geriye uyumlu genişletildi:
`label_mask`, `solve_seconds_per_exc`, `setup_seconds`, `n_iterations`, NaN anlamı, tur/birleştirme kuralı).
`/topology` bir kez yazılır; **her tasarımın** çözücü üçgenleri ve RWG sıralaması buna karşı doğrulanır, çözücü yeniden
yönlendirir/sıralarsa tasarım kendi `triangles` + `rwg/*` kopyasını saklar (`topology = "own"`). Denenen: stand-in uçak ve
yeni `rka_solve` ile çözücü üçgenleri tasarımın üçgenleriyle **birebir aynı** (RWG kenar sırası sabit) → paylaşılan topoloji.
Tasarım başına `peak_memory_bytes` de saklanır.

## 5. TRUBA

Kurallar (küme kullanım kurallarından, depoda ayrı bir belgesi yoktur; hepsi betiklere işlenmiştir): `/arf` altında conda/pip **yasak** → tek
**Apptainer imajı**; işler yalnız `/arf/scratch` altından gönderilir (`--chdir`); standart kullanıcı **160 eşzamanlı çekirdek**;
**scratch dosyaları 30 gün sonra silinir** (yedek yok); `--time` zorunlu; "TRUBA'da uygulama geliştirme yok" → imaj
tekrarlanabilir derlenir, kümede yalnız çalıştırılır; login düğümünde ağır iş yok.

Dosyalar (`cluster/truba/`): `rka.def` (imaj tarifi), `config.sh`, `setup_env.sh`, `gen_shard.sbatch`, `submit_datagen.sh`,
`status.sh`, `dry_sbatch.sh`, `collect.sh`, `manifests/`.

**İmaj (`rka.def`)**: Ubuntu 22.04; cmake, g++, ninja, `libeigen3-dev libhdf5-dev nlohmann-json3-dev libgtest-dev`; gmsh tekerleği
için GL/X11 kütüphaneleri (cavity projesindeki derlemelerin dersi: `libGL.so.1`'i `libglu1-mesa` getirmez; `libgl1 libglx0
libglvnd0 libopengl0` + `libx11-6 libxext6 libxfixes3 libxrender1 libxcursor1 libxft2 libxinerama1 libsm6 libice6` +
`libgomp1 libgfortran5 libquadmath0`); numpy/scipy/h5py/gmsh/matplotlib/pytest; `rka_solve` imajın **içinde** `Release`,
**`-DRKA_NATIVE=OFF -march=x86-64-v3`** (AVX2+FMA: tüm TRUBA CPU'larında çalışır; `-march=native` yok), **MLFMA dahil**
(`core/mlfma` yoksa derleme durur; derleme sonunda `RKA_HAVE_MLFMA` kontrol edilir). `%test`: `rka_solve --version` ve küçük
küre üzerinde **MoM ve MLFMA** çözümü (RWG + katsayı çıktısıyla). Depo `python/` dizini çalışma anında da bağlanır
(`PYTHONPATH`), yani datagen kodu değişince imajı yeniden kurmak gerekmez; yalnız C++ değişince (`FORCE=1`).

**Görev boyutu ve gerekçe.** Hedef: 160 çekirdeği tam kullanmak. `barbun` (40 çekirdek/sunucu, en az 20 çekirdek/iş, çekirdek başına 8.5 GB)
→ **8 görev × 20 çekirdek = 160**. (`orfoz` en az 56 çekirdek ister → 2 görev = 112 çekirdek, 48 boş kalır; `hamsi` 28'in katları → 5×28 = 140.)
`OMP_NUM_THREADS = CPUS = 20`. MLFMA iş parçacığı ölçeklenmesi 4 çekirdekten yukarısı için **ölçülmedi**; bütçe 20 iş
parçacığı için verim 0.75 varsayar (8 için 0.9). Ölçekleme kötü çıkarsa `PROCS_PER_TASK=2` (görev başına 2 süreç × 10 iş parçacığı; her süreç ayrı
shard `…_p0/_p1`) ya da `CPUS=20` yerine daha çok görev. Bellek: MLFMA ≈ 4–7 KB/bilinmeyen + GMRES tabanı (0.8 KB/bilinmeyen) →
N = 66.5k için ≲ 0.5 GB, 155k için ≲ 1.1 GB; `MEM=24G` bol cömerttir (pilot dense MoM: 16·N² = 5.1 GB → `16G`). Görev başına 4 tasarım,
`TIME=1-00:00:00` (N = 66.5k: 6 saat civarı; N = 155k: 17 saat, yineleme ×5 ise 25 saat → `TIME=2-00:00:00`; devam edilebilir olduğu için
aşım güvenlidir).

### Adım adım

```bash
# 0) bir kez: VPN + ssh arf-ui1; depoyu klonla; ACCOUNT'u config.sh'ta ya da ortamda ver
git clone <repo> ~/rka_operator_network && cd ~/rka_operator_network

# 1) imajı kur (debug düğümünde derler, ~15 dk; internet gerekir). Alternatif: başka Linux'ta
#    apptainer build --fakeroot rka.sif cluster/truba/rka.def  ve  rsync ile ~/containers/rka.sif
ACCOUNT=<hesap> bash cluster/truba/setup_env.sh

# 2) IGES dosyasını önbelleğe koy (hesaplama düğümünde internet yoksa; bilgisayarınızdan)
#    scp "Closed-Duct_PRIME_model_s7.igs" arf-ui1:/arf/scratch/$USER/rka_surrogate/cache/

# 3) komutları görmek için kuru koşu (gönderilmez)
bash cluster/truba/dry_sbatch.sh                       # PROFILE=large; PROFILE=pilot için ayrıca

# 4) PİLOT (large profili): 3 tasarım × 1 frekans (12.5 GHz) × 362 uyarım — yineleme/süre/bellek ölçümü
ACCOUNT=<hesap> bash cluster/truba/submit_datagen.sh pilot
bash cluster/truba/status.sh                           # bitince: yineleme, s/uyarım, setup, tepe bellek
python3 -m rka_py.datagen budget --profile large --iter-factor <ölçülen>   # bütçeyi düzelt (§7)

# 5) üretim: 240 tasarım, 60 görev, aynı anda ≤ 8 (160 çekirdek)
ACCOUNT=<hesap> bash cluster/truba/submit_datagen.sh run
bash cluster/truba/status.sh                           # ilerleme; takılan/süresi dolan görevler için aynı komutu YENİDEN çalıştır
bash cluster/truba/submit_datagen.sh run               # yalnız eksik görevleri gönderir (task_NNNNN.done yok olanlar)

# 5b) İHA ailesi (uav1): her tasarım yeniden ağlanır, N her tasarımda farklı; iş kuyruğu: cluster/truba/README.md
FORCE=1 bash cluster/truba/setup_env.sh                                   # bir kez: rka_solve 0.2 (8 uyarım birlikte)
PROFILE=uav1 MAX_DESIGNS=256 bash cluster/truba/submit_datagen.sh run     # yetmezse MAX_DESIGNS=512 ile aynı komut

# 5c) Geniş aralıklı İHA (uav2): 256 tasarım, 9,65 GHz, N ~ 1 milyon; ağlar istenirse önceden hazırlanır (README)
PROFILE=uav2 bash cluster/truba/submit_datagen.sh pilot
PROFILE=uav2 bash cluster/truba/submit_datagen.sh run

# 6) toplama: scratch 30 gün sonra silinir! Her parti bittikçe:
bash cluster/truba/collect.sh                          # shard + manifest + log → ~/rka_surrogate_backup/<TAG>/
MAX_GB=15 bash cluster/truba/collect.sh export         # + Drive/Colab için ince kopya (boyutu yazar)
```

`PROFILE=pilot` ile aynı komutlar 18k MoM ailesini (330 tasarım) üretir. Her `config.sh` değişkeni ortamdan geçersiz kılınır
(`CPUS=… MAX_PARALLEL=… MEM=… TIME=… DESIGNS_PER_TASK=…`); `MAX_PARALLEL` verilmezse `CORE_LIMIT / CPUS` olur; `CORE_LIMIT` SLURM'dan okunur (`sacctmgr`: ilişki GrpTRES ya da QOS MaxTRESPU `cpu=`), bulunamazsa 224; `CORE_LIMIT=320` gibi elle de verilebilir. `run` görevleri CPU kuyruk havuzuna gönderir (`GEN_PARTITIONS`, varsayılan `orfoz:56,hamsi:56,barbun:20`): her kuyruğa bir işçi dizisi; yer açılan kuyruktaki işçi sıradaki boş görevi kilitler (`shards/claims/`), görev iki kez çalışmaz. `PARTITION=barbun` eski tek kuyruk davranışı. `MAX_PARALLEL × CPUS > CORE_LIMIT` ise `config.sh` hata verir.

**Pilot (large profilinin) planı.** Amaç: tam üretimden önce 3 tasarım × 1 frekans × 362 uyarım ile
(i) uçak için GMRES yineleme sayısını (bütçedeki varsayım: küre yinelemesinin **3.5×'ı**, makul aralık 2–5×), (ii) uyarım başına
ve kurulum süresini, (iii) 20 iş parçacığında ölçeklenmeyi, (iv) tepe belleği, (v) gerçek N'yi ölçmek. `status.sh` çıktısındaki
"iterations", "s / excitation", "setup s / frequency", "peak memory" satırlarını okuyun; `budget --iter-factor <ort. yineleme / 14.0>`
(N = 66.5k için küre yinelemesi ≈ 14–16) ile tabloyu yenileyin. Karar kuralı: ölçülen toplam < ~2 gün/160 çekirdek ise tam üretim;
aksi hâlde `--frac-exc`/`--frac-freq` ile kesir stratejisi (§7). Kıyas için `solver.preconditioner = "none"` ile de bir tasarım
denenebilir (SAI kurulumu ≈ 20 matvec; küre için "none" ≈ aynı toplam süre, uçak için ölçülmeli).

## 6. Depolama ve Drive'a kopya

Tasarım başına (float32): σ + F_re + F_im = 9·362·2·4·3 B ≈ 78 KB (küçük); **katsayılar baskındır**: `Nf · Nc · N · 8` B.

| | N | katsayılar / tasarım | tasarım başı | 240 (330) tasarım |
|---|---|---|---|---|
| pilot | 17 796 | 5·37·17.8k·8 = 26 MB | 27 MB | 8.9 GB (330 tasarım) |
| large | 66 513 | 9·19·66.5k·8 = 91 MB | 93 MB | **22 GB** (kalıcı, TRUBA'da) |
| large, ağ 1.25 mm | ≈ 155 000 | 9·19·155k·8 = 212 MB | 217 MB | **52 GB** |

`python -m rka_py.datagen export --out drive_shards/ [--coeff-freqs 0,4,8] [--coeff-every 3] [--max-gb 15] shards/*.h5` hepsini
(σ, F, maske, süreler, köşeler, topoloji) aynen kopyalar, **katsayıları yalnız seçilen frekans ve saklanan uyarımlar için** yazar
(dizi biçimi aynı, kesilen parçalar NaN okunur — dosya geçerli bir shard'dır). `--coeff-freqs` verilmezse bütçeyi (`--max-gb`, vars. 15)
aşmayacak sayıda frekans eşit aralıkla (uçlar dahil) seçilir: large N = 66.5k için **6 frekans ≈ 14.6 GB** (örn. 0,2,3,5,6,8),
N = 155k için 2 frekans ≈ 11 GB. Boyut komut çıktısında yazılır. `--coeff-every n`: saklanan uyarımların her n-incisi
(n **tek** seçilirse iki polarizasyon da kalır). Sonra `drive_shards/` bilgisayarınızdan Google Drive'a (rclone/rsync ile
`~/rka_surrogate_backup/<TAG>/drive_shards/` → Drive); Colab'da `ShardSet(glob(...))` ile okunur.

## 7. Bütçe

### Maliyet modeli (`rka_py/datagen/budget.py`)

**Dense MoM + LU (pilot):** `t = A·N² + B·N³ + n_exc·C·N²` (doldurma ∝ N², LU ∝ N³). Burada ölçüldü (stand-in uçak, 4 iş parçacığı,
38 uyarım, paylaşılan 4 çekirdekli makine → üst sınır): N = 2124: 1.19 s, 3864: 3.42 s, 6114: 10.1 s, 7893: 23.9 s (tepe bellek 151 → 1107 MB ≈ 16·N²). Kontrol noktası: gerçek PRIME,
N = 14 847 (12 mm ağ, 5.12 GHz), 3 iş parçacığı, 74 uyarım: **158 s** (model 4 iş parçacığı için ≈ 96 s + uyarımlar verir → model ≈ 1.5× iyimser olabilir).
En küçük kareler: A = 1.95e-7, B = 1.63e-11 s, C = 6e-10 s (uyarım başına geri-yerine koyma + uzak alan). Ekstrapolasyon N = 17 796:
dolum ≈ 62 s + LU ≈ 92 s = **≈ 155 s/frekans** (4 iş parçacığı; üstel uydurmayla 196 s; kontrol noktasına göre 250 s'ye kadar çıkabilir) + 362 uyarım × 0.19 s ≈ 70 s → **≈ 3.7 dk/frekans**,
5 frekans ≈ **19 dk/tasarım (4 iş parçacığı)**, 8 iş parçacığında ≈ 10 dk. **TRUBA pilotunda doğrulanmalıdır** (özellikle LU'nun
`rka_solve` içindeki çok çekirdekli verimi).

**MLFMA + GMRES (large):** kurulum, SAI ve matvec süreleri `core/mlfma/README.md`'deki ölçülmüş ölçeklemeden (küre, CFIE, 4 iş parçacığı:
N = 9.7k→1.0M; matvec 0.017→2.0 s; 11→23 yineleme) log-log enterpolasyonla; **varsayım: uçak, kürenin yinelemesinin 3.5× fazlasını
ister (2–5×)**; uyarım maliyeti = yineleme × matvec × 1.25 (önkoşul + ortogonalleştirme); 4→20 iş parçacığı verimi 0.75 (varsayım).
Ölçülecek: TRUBA pilotu.

### Pilot profili (330 tasarım ≈ 300)

| N | s/uyarım | setup s/frekans | tam tasarım duvar süresi (8 it.) | çekirdek-saat/tasarım | toplam çekirdek-saat (300) | 160 çekirdekte | tepe bellek | GB/tasarım | GB toplam |
|---|---|---|---|---|---|---|---|---|---|
| 17 796 | 0.11 | 85 | 0.17 sa | 1.4 | **≈ 410** | **< 1 saat** (≈ 0.1 gün) | 5.1 GB | 0.027 | 8.1 |

### Large profili (240 tasarım × 9 frekans × 362 uyarım = 782 k MLFMA çözümü, 20 iş parçacığı/görev, 8 eşzamanlı görev)

| N | GMRES yineleme (varsayım) | s/uyarım | tam tasarım duvar süresi | çekirdek-saat/tasarım | **toplam çekirdek-saat (240)** | **160 çekirdekte süre** (verim 0.95) | tepe bellek/görev | GB/tasarım | GB toplam |
|---|---|---|---|---|---|---|---|---|---|
| **66 513** (λ/10) | 29 (×2) | 0.97 | 0.88 sa | 17.6 | 4 200 | **1.2 gün** | ≈ 0.4–0.5 GB | 0.093 | 22 |
| **66 513** | **50 (×3.5)** | 1.69 | 1.53 sa | 30.7 | **7 400** | **2.0 gün** | | | |
| 66 513 | 72 (×5) | 2.41 | 2.19 sa | 43.8 | 10 500 | 2.9 gün | | | |
| 155 000 (λ/16) | 34 (×2) | 2.72 | 2.5 sa | 49.5 | 11 900 (≈ koordinatörün 13 k tahmini) | 3.3 gün | ≈ 1.1 GB | 0.217 | 52 |
| 155 000 | **59 (×3.5)** | 4.76 | 4.3 sa | 86.5 | **20 750** | **5.7 gün** | | | |
| 155 000 | 84 (×5) | 6.80 | 6.2 sa | 123.4 | 29 600 | 8.1 gün | | | |

> Varsayım (açıkça): *uçağın GMRES yinelemesi kürenin 2–5 katıdır (tabloda 3.5×)*; kapalı bir PEC küre için CFIE iyi koşulludur,
> uçakta kuyruk–gövde / kanat–gövde köşeleri ve kanal ağzı yineleme sayısını artırır. TRUBA pilotu bu çarpanı ölçecek ve tablo
> `budget --iter-factor` ile yeniden hesaplanacak. Görev başına 4 tasarım: N = 66.5k için ≈ 6 saat, N = 155k için ≈ 17 saat.

### Kesir stratejisi (başarı ölçütü: T'nin kesri + tahmin ≪ T)

Maliyet ≈ `(200·f_tasarım·f_etiket + test + OOD tasarımları (tam, 40)) × çekirdek-saat/tasarım` (MLFMA'da etiket kesri doğrudan zaman).
N = 66.5k, ×3.5 (30.7 çekirdek-saat/tasarım; tam T = 7 400):

| train tasarım kesri | uyarım kesri | maliyet (çekirdek-saat) | T'nin oranı | 160 çekirdekte |
|---|---|---|---|---|
| 1 | 1 | 7 430 | 1.00 | 2.0 gün |
| 0.5 | 0.5 | 2 790 | 0.38 | 0.7 gün |
| 0.5 | 0.25 | 2 010 | 0.27 | 0.5 gün |
| 0.25 | 0.25 | 1 625 | 0.22 | 0.4 gün |
| 0.25 | 0.10 | 1 390 | 0.19 | 0.4 gün |

Tam simüle edilen test + OOD kümesi (40 tasarım) kesirli senaryoların baskın payıdır (≈ 1 230 çekirdek-saat); ayrı raporlanır, istenirse
`--n-test-full` ile küçültülebilir. Maliyet raporu: `inspect` "estimated cost of a FULL design" ve "spent solver wall time" satırlarını verir
(`solve_seconds_per_exc`, `setup_seconds` üzerinden).

## 8. Temel PRIME'ı Austin ölçümüyle karşılaştırma (sahip çalıştıracak; 18k çözüm burada koşulmadı)

Kabul ölçütü (plan Faz 1): ölçümle **≲ 1 dB** (Austin ölçütü: ikisi de max(ref) − 80 dB'de kırpılır, φ boyunca ortalama |fark|; VV = σθθ, HH = σφφ).
Veri: `IVA-Reference Data.zip` (`Problem IV-PRIME Aircrafts/Problem Set IVA-PEC Closed-Duct PRIME Aircrafts/`), dosyalar
`meas.m1_rcs.IV.A.s1.f10.V.txt` / `.H.txt` (ölçüm, sütunlar: frekans θ φ dBsm), `ref_rcs*…` (Austin referans simülasyonu).
Frekans **5.12 GHz** (ölçek modeli, λ/10 = 5.86 mm → N ≈ 18 bin).

```bash
# TRUBA (debug düğümü, 8 çekirdek, ~6 GB, ~10–15 dk) — imajın içinde:
srun -p debug -A <hesap> --chdir=/arf/scratch/$USER/rka_run -c 8 --time=1:00:00 \
  apptainer exec --bind $REPO,$DATA_ROOT --env PYTHONPATH=$REPO/python --env RKA_DATAGEN_CACHE=$DATA_ROOT/cache \
  ~/containers/rka.sif python3 -m rka_py.datagen.baseline --freq-ghz 5.12 --out $DATA_ROOT/baseline_5p12 --threads 8
# Colab / yerel (aynı komut; RKA_SOLVER_PATH=rka_solve yolu; ≥ 8 GB RAM):  python -m rka_py.datagen.baseline --freq-ghz 5.12 --out baseline
```

Komut kodu doğrulandı (gerçek PRIME, kaba 12 mm ağ ve φ adımı 5° ile uçtan uca çalıştı: N = 14.8k, 158 s, Austin hatası VV 2.2 dB / HH 6.3 dB — kaba ağ ve seyrek örnekleme nedeniyle beklenen; kabul testi değildir). Komut: taban ağı üretir (λ/10, 5.12 GHz), MoM+LU ile φ 0–180° (adım 1°) × {θ, φ} çözer, referans zip'i indirir, **VV ve HH için ölçüm
ve referansla Austin hatasını** yazdırır ve `baseline.png` / `baseline.json` üretir. Alternatif: `notebooks/` altındaki Colab defteri
(arayüz üzerinden, 5.12 GHz önerilir). Hata ≫ 1 dB ise sırayla: ağ yoğunluğu (`--edge-mm 4`), CFIE/EFIE (kapalı kanal),
ölçek (0.0155), kanal ağzı/delik kapamaları.

## 9. Sorun giderme (TRUBA dersleri)

| belirti | neden / çözüm |
|---|---|
| `Lutfen islerinizi /arf/scratch/ dizini altinda calistiriniz` | işler yalnız scratch'ten; betikler `--chdir=$JOB_CWD` ekler (config.sh). Elle `sbatch` çağırırken de ekleyin. |
| `AssocGrpCpuLimit` (iş bekliyor) | eşzamanlı çekirdek sınırı aşıldı; `MAX_PARALLEL × CPUS ≤ CORE_LIMIT` (config.sh denetler; sınırı `sacctmgr show assoc user=$USER format=GrpTRES` gösterir). `AssocGrpCPUMinutesLimit`: çekirdek-saat kotası bitti → `trubadestek@tubitak.gov.tr`. |
| orfoz'da iş reddedildi / bekliyor | orfoz en az 56 çekirdek ister (56'nın katları); küçük görev için `barbun` (≥ 20) / `hamsi` (≥ 28). |
| imaj kurulumunda `libGL.so.1` / `libquadmath.so.0` yok | `rka.def` bunları kurar; yeni bir "not found" çıkarsa `%post` sonundaki eksik-kütüphane listesine bakın ve apt satırına ekleyin. |
| `apptainer: bind source path … does not exist` | bağlanan klasörler önceden olmalı: `container_prefix` `DATA_ROOT` ve `CACHE_DIR`'i oluşturur; `EXTRA_BIND` için sen. |
| `pip install` / conda denemek | `/arf` altında yasak; her şey imajda. Python bağımlılığı eklemek için `rka.def`'i değiştirip `FORCE=1 setup_env.sh`. |
| `--time` verilmedi → iş 1–2 dk'da ölür | `TIME` zorunlu (config.sh). Bekleyen işin süresi sonradan değişmez → `scancel` + yeniden gönder. |
| görev süre sınırında öldü | normal: aynı `submit_datagen.sh run` bitmiş frekans koşularından devam eder (`work/<id>/*.json`). `--time-budget-h` görev bitmeden temiz çıkış sağlar (çıkış kodu 75). |
| `base` aşamasında indirme hatası | hesaplama düğümünde internet olmayabilir: IGES'i `scp` ile `$DATA_ROOT/cache/`'e koyun. |
| `rka_solve exit …: … method mlfma` hatası | imaj MLFMA'sız derlenmiş: `rka.def` bunu reddeder; `core/mlfma` var mı? `RKA_SOLVE_USE_MLFMA=ON`. |
| OOM (`oom-kill`) | `MEM` artırın (N büyüdükçe 4–7 KB/bilinmeyen + SAI geçici kopyası ≈ +3 KB/bilinmeyen). |
| GMRES yakınsamıyor / çok yineleme | `solver.preconditioner` (`sai` ↔ `none`), `restart ≥ 100`; `inspect` "iterations" p95/max, `max_rel_residual`. |
| scratch'te dosyalar kayboldu | 30 gün kuralı: `collect.sh`'ı düzenli çalıştırın; `status.sh` hâlâ scratch'teki shard'ları sayar. |
| `inode` kotası (500k dosya) | shard başına tek dosya, `work/` bitince temizlenir (`--keep-work` kullanmayın); `shopt` ile `tar`. |

## 10. Açık noktalar / varsayımlar

- **large N = 66.5k** (λ/10 @ 15 GHz, Gmsh): istenen ≈ 155k için `--mesh-edge-mm 1.25` gerekir; sahibin kararı. Her iki N için bütçe verildi.
- **Uçak GMRES yineleme çarpanı (3.5×)** ve **20 iş parçacığı verimi (0.75)** varsayımdır → TRUBA pilotu.
- MoM LU süresi N = 7.9k'ya kadar ölçülen noktalardan ekstrapole edildi (N = 17.8k, 5 GB); gerçek `rka_solve` çok çekirdekli verimi pilot koşuda doğrulanmalı.
- Morph aralıkları (özellikle `sweep_deg`, `span_scale`) PRIME'ın RKA duyarlılığı ile teyit edilmedi; geçerlilik kriterleriyle sınırlı. OOD (%15 dışı) tasarımlar da geçerli bulundu.
- `coeff_every = 20` polarizasyonu dönüşümlü seçer (19 uyarım/frekans), düz "e % 20 == 0" değil (yalnız θ olurdu).
- `datagen/inspect.py` dosya adı stdlib `inspect` ile aynıdır (istenen `python -m rka_py.datagen.inspect` için); `rka_py/datagen/` dizininden **çalışma dizini olarak** python başlatmayın.
