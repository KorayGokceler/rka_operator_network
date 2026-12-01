# Doğrulama (validation) paketi

Çözücünün (`rka_solve`: MoM + MLFMA) sonuçlarını analitik/benchmark referanslarla karşılaştıran
araçlar. Konvansiyonlar `docs/CONVENTIONS.md` ile bağlayıcıdır (exp(+jωt), gelen dalga
"(θi,φi) yönünden gelir", σ_pq: p = alma, q = verici kutuplama).

| Dosya | İşlev |
|---|---|
| `benchmarks.py` | Standart vakalar: ağ üretimi (`rka_py.geometry`) + `job.json` (solver_cli.md) |
| `compare.py` | `result.h5` (result_hdf5.md) ↔ referans: dB hata istatistikleri + PNG grafik |
| `synthetic.py` | Mie çözümünden sentetik `result.h5` (gerçek çözücü yokken `compare.py` testi için) |
| `reference/` | Harici referans verisi (EMCC ölçümleri vb.) için yer; `*.h5` dışında her şey eklenebilir |

Önkoşul: `pip install -e python` (numpy, scipy, h5py; ağ üretimi için gmsh, grafik için matplotlib).

## Vakalar

| Vaka | Geometri / frekans | Tarama | Referans |
|---|---|---|---|
| `sphere_ka1`, `sphere_ka3`, `sphere_ka10` | PEC küre a = 1 m, ka = 1, 3, 10 (47.7 / 143 / 477 MHz) | bistatik, θi = 0, gözlem θ = 0..180° (φ = 0, 90°) | Mie (`rka_py.analytic`) |
| `sphere_ka3_mono` | aynı, ka = 3 | monostatik θ = 0..180° / 30° | Mie |
| `plate_po` | 0.5 × 0.5 m plaka, 3 GHz (5λ), EFIE | monostatik θ = 0..60°, φ = 0 | Fiziksel Optik (`po_plate_monostatic`) |
| `ogive_1.18ghz`, `ogive_9ghz` | EMCC ogive (10 in, r = 1 in, 22.62°) | monostatik, θ = 90°, φ = 0..180° | EMCC verisi (dahil değil) |
| `almond_1.19ghz`, `almond_7ghz`, `almond_9.92ghz` | NASA badem (9.936 in) | aynı | EMCC verisi |
| `double_ogive_9ghz` | çift ogive | aynı | EMCC verisi |
| `cone_sphere_9ghz` | koni-küre (7°) — büyük, MLFMA | aynı | EMCC verisi |

Notlar:
* EMCC hedeflerinden yalnızca **ogive** yayınlanmış geometriyle birebir uyumludur. Badem, çift
  ogive ve koni-küre boyutları yeniden kurgudur (bkz. `python/rka_py/geometry/shapes.py`);
  birebir EMCC verisi gerekiyorsa Woo vd. (IEEE AP Magazine 35(1), 1993) formülleri ile
  değiştirilmeli ve frekanslar şartnameden doğrulanmalıdır.
* EMCC ölçüm verisi depoda yoktur. `validation/reference/<vaka>.csv` (başlık:
  `angle_deg,sigma_dbsm[,pol]`) olarak eklenirse `compare.py --reference csv` ile kullanılır.
* Eksen düzeni: gövde ekseni x, uç +x yönünde; uç-üstü (tip-on) gelme (θ, φ) = (90°, 0°).
  θ-kutuplama = z (dikey, VV), φ-kutuplama = xy düzleminde (yatay, HH).

## Çalıştırma

```bash
# vakaları listele
python validation/benchmarks.py list

# mesh + job.json üret (bellek/zaman için "heavy" olanlar --all'a dahil değildir)
python validation/benchmarks.py build sphere_ka1 sphere_ka3 plate_po --out /tmp/rka_bench
python validation/benchmarks.py build --all --out /tmp/rka_bench --epw 10

# çözücüyü çalıştır (gerçek CLI hazır olduğunda)
rka_solve --config /tmp/rka_bench/sphere_ka3/job.json --output /tmp/rka_bench/sphere_ka3/result.h5

# karşılaştır
python validation/compare.py /tmp/rka_bench/sphere_ka3/result.h5 --reference mie --radius 1.0 \
       --out /tmp/rka_bench/plots --tol-db 0.5
python validation/compare.py plate/result.h5 --reference po --plate 0.5 0.5 --tol-db 1.5
python validation/compare.py almond/result.h5 --reference csv --reference-csv validation/reference/almond_1.19ghz.csv
```

`compare.py` her (alma, verici) kutuplama çifti için dB hatasını `10·log10(σ_çözücü/σ_ref)`
olarak hesaplar (referans tepe değerinin `--dynamic-range` dB (varsayılan 40) altındaki
noktalar — sıfır noktaları — hariç; çapraz kutuplama yalnızca `--include-cross` ile sayılır),
rms/ortalama/maksimum hatayı yazar ve PNG üretir (çözücü vs. referans + hata paneli). Çıkış
kodu: rms hata ≤ `--tol-db` ise 0 (Faz 1 hedefi: küre için < 0.5 dB), değilse 1.

Python'dan:

```python
from validation import compare
r = compare.compare("result.h5", "mie", radius_m=1.0, out_png="plots/sphere.png")
print(r["rms_db"], r["max_abs_db"])
```

## Test

```bash
python -m pytest python/tests -q -k "analytic or geometry"
```

Testler Mie serisini (Rayleigh/optik limit, optik teorem, saçılan güç = sönüm, karşılıklılık),
tüm geometrileri (kapalılık, normal yönü, hacim, N ≈ 1.5·Nt), mesh okuma/yazma gidiş-dönüşünü
ve `compare.py`'yi (Mie'den üretilmiş sentetik `result.h5`) kapsar.
