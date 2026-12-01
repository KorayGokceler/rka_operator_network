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
