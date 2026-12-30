> **Araştırma notu, bağlayıcı değil.** 2026-12-01 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# RKA (RCS) Tam Dalga Çözücü — Proje Planı

PEC hedefler için 3B tam dalga RCS çözücüsü: **RWG tabanlı MoM (EFIE/MFIE/CFIE)** +
**MLFMA** ile yüksek bilinmeyen sayısı, **web arayüzü** ile görselleştirme.

**İlk aşama hedefi: N = 1.000.000 bilinmeyen** (≈30λ çaplı PEC küre), 4 çekirdek / 15 GB RAM,
toplam bellek ≤ 12 GB, MLFMA matris-vektör hatası ≤ 1e-3.

## Mimari

```
  Web arayüzü (React + TS + three.js + Plotly)          frontend/
          │  REST + WebSocket  (docs/contracts/rest_api.md)
  Backend (FastAPI, iş kuyruğu, geometri üretimi)         backend/
          │  süreç başlatma + JSON Lines ilerleme  (docs/contracts/solver_cli.md)
          │  sonuç dosyası HDF5                     (docs/contracts/result_hdf5.md)
  rka_solve (C++20 CLI)                                   apps/rka_solve
   ├─ core/geometry    ağ okuma, RWG topolojisi, normaller
   ├─ core/quadrature  üçgen Gauss kuralları, tekil integraller
   ├─ core/mom         EFIE/MFIE/CFIE, uyarım, uzak alan, RCS
   ├─ core/solver      GMRES/FGMRES/BiCGStab, ön koşullayıcılar
   ├─ core/mlfma       oktree, agregasyon/translasyon/disagregasyon
   └─ core/io          HDF5 yazımı, job.json okuma
  Python paketi rka_py                                     python/rka_py
   ├─ analytic         Mie serisi (PEC küre) referans çözümleri
   ├─ geometry         Gmsh ile benchmark geometrileri
   └─ io               HDF5 sonuç okuyucu
  Doğrulama betikleri ve referans veriler                 validation/
```

Konvansiyonlar (zaman, açı, polarizasyon, RCS tanımı): `docs/CONVENTIONS.md` — bağlayıcıdır.

## Fazlar

| Dalga | Modül | Çıktı / ölçüt |
|---|---|---|
| 1 | core/geometry + quadrature + mom | Yoğun MoM ile küre RCS'i Mie ile < 0.5 dB uyumlu |
| 1 | core/solver | GMRES/BiCGStab + blok-Jacobi/ILU0, birim testleri |
| 1 | python/rka_py analytic+geometry, validation/ | Mie serisi, benchmark geometrileri |
| 1 | backend/ | FastAPI + mock çözücü, tüm API sözleşmesi |
| 1 | frontend/ | Web arayüzü (mock veri ile çalışır) |
| 2 | core/mlfma | Matris-vektör hatası ≤ 1e-3, O(N log N) ölçekleme |
| 2 | core/io + apps/rka_solve | Gerçek CLI, backend ile uçtan uca çalışma |
| 3 | Ölçek | 1M bilinmeyen, bellek/hız optimizasyonu, SAI ön koşullayıcı |
| 4 | İleri | MPI/GPU, frekans taraması, ISAR, operatör ağı için veri seti üretimi |

## Durum (Faz 1 sonu, 1 Aralık 2026 kaydı; sonrasında eklenenler CHANGELOG.md dosyasında)

**1M bilinmeyen kabul testi geçti** — PEC küre, N = 1.004.670, CFIE, MLFMA (9 seviye), 4 çekirdek:
toplam 141 s, tepe bellek 7.2 GB (hedef ≤ 12 GB), GMRES+SAI 23 iterasyon, monostatik RCS hatası
−0.19 dB (tol 1e-3) / −0.026 dB (tol 1e-4). MLFMA matris-vektör hatası 3 hanede 2.5–6e-4.

| N | Seviye | Kurulum | Matvec | İter. | Toplam | Tepe RAM | RCS hatası |
|---|---|---|---|---|---|---|---|
| 9.720 | 5 | 0.9 s | 0.017 s | 11 | 1.1 s | 0.07 GB | −0.05 dB |
| 50.430 | 6 | 4.4 s | 0.076 s | 14 | 5.6 s | 0.35 GB | +0.08 dB |
| 201.720 | 7 | 17 s | 0.32 s | 18 | 23 s | 1.4 GB | +0.02 dB |
| 499.230 | 8 | 43 s | 1.02 s | 20 | 65 s | 3.6 GB | −0.12 dB |
| 1.004.670 | 9 | 91 s | 2.0 s | 23 | 141 s | 7.2 GB | −0.19 dB |

Ayrıntılar: core/mlfma/README.md. Sonraki iyileştirmeler: SAI kurulumunda yakın alan kopyasını
kaldırmak (tepe belleği ~3 GB düşürür), yakın alan doldurmada üçgen-çifti paylaşımı ve EFIE
simetrisi (~2× hız), çok sağ taraflı (blok) GMRES ile monostatik taramaların hızlandırılması.

## Doğrulama
1. PEC küre ↔ Mie serisi (monostatik frekans taraması + bistatik desen)
2. MLFMA ↔ yoğun MoM matris-vektör karşılaştırması
3. EMCC benchmark'ları: NASA badem, ogive, çift ogive, koni-küre
4. Kare plaka ↔ Fiziksel Optik (yüksek frekans)
5. N'ye göre süre / bellek ölçekleme grafikleri

## Derleme
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```
