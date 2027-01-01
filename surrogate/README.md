# rka_surrogate — RKA için sinir operatörü (Faz 0 altyapısı)

Ağ, bir PEC cismin **RWG yüzey-akım katsayılarını** doğrudan tahmin eder; RKA (σ) bu akımlardan **uzak alan
integraliyle** (CONVENTIONS.md; öğrenilen parametre yok, türevlenebilir) hesaplanır. Rayleigh–Ritz yok. Plan:
`docs/arsiv/NEURAL_OPERATOR_PLAN.md`. Kaynak katmanlar `rf_cavity_neural_operator@48c60b6` reposundan uyarlandı
(`layers.py`, `train.py`, `config.py`; dosya başlıklarında belirtilmiştir).

```
pip install -e surrogate          # torch, numpy, scipy, h5py, pyyaml, pytorch-lightning
python -m pytest surrogate/tests -q            # (rka_solve derlenmiş olmalı; yoksa solver testleri atlanır)
python -m rka_surrogate.train --config surrogate/configs/base.yaml --override data.shards='data/*.h5' model.dim=96
```

## 1. Mimari ve veri akışı

```
shard (H5, docs/contracts/surrogate_dataset.md)
  └─ per design (bir kez, CPU, önbellekli): RWG özellikleri → token seçimi (T ≤ bütçe) → token→RWG enterpolasyon
  └─ batch: tokenlar + köşeler/üçgenler/RWG topolojisi + uyarım listesi + etiketler (σ, F, katsayı alt kümesi) + maskeler

trunk (tasarım ve frekans başına BİR kez):
   RFF(x/L) ⊕ RFF(x/λ)  (çok ölçekli)  +  statik özellikler  → MLP
   n_blocks × [ kütle-farkında lineer dikkat + FFN (küresel)  →  yerel mesaj geçirme (token grafı) ],  her blok kL ile FiLM
excitation head (uyarım başına, hafif):
   FiLM(k̂ᵢ, ê, pol, kL) ∘ trunk  +  yerel geliş özellikleri → zarf akımı düzeltmesi ΔJ̃ (teğet, karmaşık)
   J̃ = J̃_PO + ΔJ̃        (J̃_PO = 2 n×H_inc, gölgede 0;  config: po_residual)
sabit/fiziksel katman (öğrenilmez):
   Ĩ_n = ν_n · Σ_j w_nj J̃(token_j)        (sparse enterpolasyon, tasarım başına bir kez)
   I_n = exp(−jk k̂ᵢ·c_n) Ĩ_n             (faz çıkarımı; config: phase_extraction)
   F   = −(jkη₀/4π)(I − r̂r̂) Σ_n I_n Σ_q wf_nq exp(+jk r̂·r_q),   σ = 4π|F_p|²
```

**Mimari seçenekleri** (`model.backbone`: `galerkin` | `transolver` | `anchor`, `model.head_mix_layers`) ve bunları
karşılaştıran tarama aracı (`python -m rka_surrogate.sweep`): `docs/arsiv/SURROGATE_RESEARCH.md`.

**Doğrusal uyarım başlığı** (`model.head: linear`, `rka_surrogate/linear_head.py`): akım = L(geometri, frekans) · gelen dalga.
Matrisleri geometriden gövde üretir; gelen dalga bilinir ve bu matrislerden aktivasyon olmadan geçer.
`model.decoder: query` ile birlikte her RWG'nin akımı doğrudan tahmin edilir: eğitimde her adım rastgele seçilen
`data.n_query` RWG'de, tahminde parça parça bütün RWG'lerde. 1 milyon bilinmeyenli İHA ayarı
`configs/sweeps/uav_1m_linear.yaml` (arayüzde "İHA, 1 milyon"); bu boyutta henüz eğitilmedi.
Uzak alan kayıplarının (`loss.sigma`, `F`, `sector`, `rank`) ağırlığı 0 ise eğitim adımı yalnız token ve sorgu RWG'lerini
okur; bütün yüzey doğrulama ve tahminde çözülür.

Modül haritası: `rwg.py` (topoloji + kuadratür, C++ ile aynı sıra/kural) · `farfield.py` (parçalı, checkpoint'li uzak alan) ·
`physics.py` (gelen alan, PO, faz çıkarımı) · `features.py` · `interp.py` (token seçimi + enterpolasyon) · `layers.py` ·
`model.py` (`RcsOperator`) · `data.py` · `losses.py` · `metrics.py` · `train.py` · `inference.py` ·
`evaluate.py` · `acquire.py` · `export_guess.py` · `baselines.py` (GP/MLP) · `tools/` (mesh üreteçleri, sentetik shard).

### Kararlar (kodda belgeli)
* **Faz çıkarımı:** `I_n = e^{−jk k̂ᵢ·c_n} Ĩ_n`, `c_n` = RWG kenar orta noktası (RWG, akının kenar-normal bileşenini ölçer:
  `I_n ≈ J(c_n)·ν_n`). İşaretli RWG katsayısının zarfı T+/T− etiketine bağlı olduğundan ağ **Kartezyen teğet vektör zarfı**
  J̃(x) tahmin eder, katsayı zarfı `ν_n·J̃(c_n)` olur (`physics.py` başlığı).
* **Model ağı ≠ çözücü ağı:** ağ yalnız T token üzerinde çalışır (`data.token_budget`; FPS veya voksel örnekleme, token =
  RWG alt kümesi, ağırlık = destek alanı). Uzak alan her zaman **ince RWG kuadratüründe** tam fazla hesaplanır.
  Enterpolasyon: 6-B uzayda `[x, s·n̂]` en yakın k=4 token, ters-uzaklık ağırlığı (ince cisimlerde karşı yüz karışmaz).
* **Boyutsuzlaştırma:** zarf akımı `η₀J̃/|E₀|` (PO genliği 2) ile çalışır; ağın kayıp uzayı `σ/λ²` (dB farkları dBsm farklarıyla
  aynı). Frekans yalnız `kL` ile (her bloğa FiLM + RFF ölçekleri λ cinsinden). Tasarım parametreleri operatörde **yok**
  (yalnızca `baselines.py`).
* **İlk adımda ağ = PO:** head'in son katmanı sıfır başlatılır; eğitimsiz model PO tabanını verir (testle doğrulandı).
* **xz-ayna artırması** (`data.mirror_augment`): tasarım ayna-simetrikse (köşe kümesi y→−y altında aynı) φ→−φ; etiketler
  `tx θ: (F_θ, −F_φ)`, `tx φ: (−F_θ, F_φ)` (çözücüyle doğrulandı), σ aynı. Katsayı etiketleri bu görünümde maskelenir.

## 2. Doğrulama (bu makinede ölçüldü)

| Test | Sonuç |
|---|---|
| Torch uzak alanı vs `rka_solve /rcs/far_field` (küre N=1920, 28 uyarım; plaka N=2640) | göreli fark **≈ 1e-15 (fp64)**; fp32 parçalı+checkpoint ≈ 1e-5 |
| RWG topolojisi (Python) vs C++ `save_rwg` | birebir aynı sıra (küre, plaka) |
| PO plaka 3λ, Galerkin RWG projeksiyonu, broadside | σ = 87.98 m² vs `4πA²/λ²`= 91.48 (−0.17 dB; çözücünün kendi MoM'u −0.21 dB), yan loblar analitik PO ile ±0.5 % (broadside'a göre) |
| PO (nokta kolokasyon, modelin tabanı) plaka | broadside < 0.5 dB |
| Token temsil hatası, küre ka=3.1 (N=1920): T/N = 0.25 / 0.12 | σ RMS **0.002 / 0.011 dB**, katsayı bağıl hatası %1.2 / %2.5 |
| Aynı, "alt-örneklenmiş kuadratür" (uzak alanı yalnız token RWG'lerinde) | σ RMS 1.9–2.9 dB → **kullanılmıyor**, uzak alan ince kuadratürde |

Uçtan uca duman testi (5 elipsoid/küre N=480, 2 frekans, `rka_solve` ile çözülmüş sentetik shard, CPU): tek tasarıma aşırı
uyum (800 adım, 44 s) σ RMS **0.89 dB**, sektör hatası 0.28 dB; 3 tasarımla 600–700 adım: eğitim kaybı 0.92 → 0.42, görülmemiş val
tasarımında σ RMS ≈ 2.5–3.8 dB (%60 kısmi etiketle de düşer); GP / MLP temel modelleri aynı veride 4.8 / 3.6 dB (5 tasarımda anlamsız, yalnız
boru hattı doğrulaması).

## 3. Ölçekleme (N = 50 bin … 1 milyon)

Uzak alan `[B, E, N]` tensörünü hiç oluşturmaz: RWG ekseninde parçalanır (`fine_chunk`, varsayılan ~64 MB bütçe), geri
yayılımda her parça yeniden hesaplanır (`model.grad_checkpoint`), uyarımlar `exc_chunk` gruplarıyla işlenir. Sentetik UV-küre,
CPU 2 iş parçacığı, T=4096 token (Aralık 2026 ölçümü):

| N (ince RWG) | önişleme (özellik+token+enterpolasyon, bir kez) | uyarım başına ileri (CPU) | ileri+geri (16 uyarım) | ana bellek (RSS) | GPU tahmini çıkarım / eğitim |
|---|---|---|---|---|---|
| 49 923 | 4.1 s | 22 ms | 2.8 s | 1.0 GB | 0.7 / 0.8 GB |
| 199 692 | 0.7 s | 55 ms | – | 1.4 GB | 1.0 / 1.1 GB |
| 1 000 518 | 4.6 s | 293 ms | – | 2.9 GB | 2.5 / 2.7 GB |

GPU bellek tahmini (fp32): ince kuadratür 288 MB (N=1M, 6 nokta/üçgen) + parça tamponları
~0.3 GB + trunk/head (T=4096, D=128, 16 uyarım/parça) ~0.3 GB; uyarım sayısı belleği değiştirmez (parçalı). **T4 16 GB ve
A100 40 GB'a N = 1M rahat sığar**; A100'de `exc_chunk`/batch artırılabilir. Hız: GPU ölçümü yok (bu makinede GPU yok); 1M için
CPU'da uyarım başına 0.29 s ölçüldü, GPU'da 10–100× beklenir (tahmin) → 362 uyarım ≈ saniyeler–onlarca saniye, MLFMA ile uyarım
başına dakikalar. `rule_points: 3` uzak alan maliyetini yarıya indirir (çözücüyle birebir uyum istenmiyorsa).

## 4. Kısmi etiket, maliyet, aktif öğrenme, değerlendirme

* **Kısmi etiket:** her `(tasarım, frekans)` için `exc_mask`; shard'da `sigma_m2` NaN olan girdiler veya isteğe bağlı
  `/designs/<id>/exc_mask` etiketsizdir. Tüm kayıplar/metrikler maskeyi kullanır; `data.label_fraction`/`label_block` tam etiketli
  shard'larda kısmi etiketi taklit eder (deney için).
* **Maliyet:** `solve_seconds_per_exc` (f32 `(Nf, Na·Np)`, yoksa NaN → `solve_seconds/(Na·Np)`) okunur; `evaluate`:
  `hız kazancı = T_full / (T_sim + T_eğitim + T_çıkarım)`; `T_full` = tüm tasarımlar (train+val+test) × tüm uyarımlar, `T_sim` =
  kullanılan etiketler (+ tam etiketli val), test maliyeti bütçeye sayılmaz.
  `python -m rka_surrogate.evaluate --runs run_f20 run_f50 run_f100 --shards 'data/*.h5' --out report.json` bütçe oranına
  göre doğruluk tablosu verir (σ RMS dB, sektör hatası, Spearman); `--baseline gp|mlp` aynı ölçütleri çalıştırır.
* **Tanı raporu:** `python -m rka_surrogate.report --run <run> [--run <run2>] --shards 'data/*.h5' --splits test ood --out rapor/`
  → `report.md` / `report.json` / `plots/*.png`: ölçütler, co-polar dB hatasının polarizasyon, φ sektörü (φ=180° burun) ve
  örüntü tepesine göre seviye (lob / null) dökümü, en kötü 5 öğe, σ–φ grafikleri; birden çok koşu için yan yana tablo.
* **Belirsizlik:** `train.ensemble=K` → `<exp>/m0..m{K-1}` (derin topluluk); `model.dropout>0` + `--mc-samples` (MC-dropout).
  `python -m rka_surrogate.acquire --runs <ens> --pool-shards 'pool/*.h5' --block-angles 10 --budget-seconds S --out selection.json`:
  aday = (tasarım, frekans, uyarım bloğu), skor = belirsizlik(dB, std) / tahmini maliyet (bilinen maliyet, yoksa `t ~ a·N^p·f^q`
  log-log uyumu), etiketli uyarımlar seçilmez, JSON TRUBA tarafına verilir.

## 5. MLFMA için sıcak başlangıç

`rka_solve` job'unda `"solver": {"initial_guess": "guess.h5"}` (bkz. `docs/contracts/solver_cli.md`): `excitation_index`,
`coeff_re/coeff_im (Nexc, N)` → GMRES/BiCGStab başlangıç vektörü (listelenmeyen uyarımlar eski davranış; `direct` yok sayar).
Yazıcı: `python -m rka_surrogate.export_guess --run <run> --result eski_sonuc.h5 --out guess.h5` ya da
`--shard S --design ID --freq-index i --job-config job.json`. Mükemmel tahmin 0 iterasyon verir; %5 bozulmuş tahmin soğuk
başlangıçtan az iterasyon alır (entegrasyon testi, küre N≈270/1080: yoğun GMRES 13 → 11, MLFMA GMRES 15 → 10 iterasyon).

## 6. Eğitim

Eğitim arayüzden başlatılır (**Model eğitimi** sayfası; Colab'da `notebooks/rka_sunum.ipynb`) ya da komut satırından
`python -m rka_surrogate.train`; kümede `cluster/truba/submit_sweep.sh`.

GPU yapılandırmaları (large profili; `docs/arsiv/gpu-efficiency.md`): `configs/gpu16.yaml` (T4, fp16 + GradScaler),
`configs/gpu24.yaml` (L4/A10/4090, bf16), `configs/gpu24_1m.yaml` (N ≈ 1M). Önce ölçüm: `python -m rka_surrogate.tools.gpu_profile
--N 66000 --T 8192 --E 32 --B 2 --precision auto --mode both --profile prof66k` (adım süresi, adım/saat, tepe bellek, uyarım başına
çıkarım, torch.profiler tablosu). bf16/fp16 eğitimi bu sürümden önce `index_add_` hatasıyla çöküyordu; faz/uzak alan her zaman fp32.

CPU'da hızlı deneme: `python -m rka_surrogate.train --override data.shards=… model.dim=48 train.max_steps=600 train.accelerator=cpu`.
Veri yolu darboğazı olmasın diye özellikler/enterpolasyon tasarım başına bir kez hesaplanır (`data.cache_dir` ile npz önbelleği);
`__getitem__` yalnız etiket dilimler.

## 7. Bilinen sınırlar / ertelenenler
* Küçük sentetik veride (3 elipsoid, ~700 adım CPU) eğitim eğrisi düşer ama σ hatası ~3–4 dB'de kalır; gölge bölgesi
  (sürünen dalga) zarfı pürüzsüz değildir ve küçük modelle yavaş öğrenilir — gerçek veri/GPU eğitimi gerekir (Faz 3).
* Çok sadakatli (PO/LF) etiketler (`/po/*`) okunmuyor, kayıp ağırlığı yok.
* Katsayı etiketi yalnız shard'ın saklı alt kümesinde; ayna artırmasında katsayı kaybı yok.
* Değişken topolojili aileler (`/designs/<id>/triangles|rwg`) okunur ama test edilmedi.
* GPU zamanı/bellek ölçümü yapılmadı (yalnız CPU ölçümü + analitik tahmin).
