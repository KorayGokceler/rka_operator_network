# Yazılım test planı (STP)

| Doküman kodu | STP |
|---|---|
| Revizyon | A |
| Tarih | 2026-12-30 |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | Ürün geliştirme ekibi |
| Onaylayan | |

| Revizyon | Tarih | Değişiklik |
|---|---|---|
| A | 2026-12-30 | İlk yazım |

Yapı ISO/IEC/IEEE 29119-3 test planı ana başlıklarıyla uyumlu olacak biçimde düzenlenmiştir; bu bir uygunluk beyanı
değildir.

## 1. Kapsam ve amaç

Ürünün [SRS.md](SRS.md) ve [requirements.csv](requirements.csv) içindeki gereksinimlerine karşı doğrulanması. Sonuçların
fiziksel doğruluğu ayrıca [DOGRULAMA.md](DOGRULAMA.md) içinde ele alınır.

## 2. Test düzeyleri ve test öğeleri

| Düzey | Araç | Klasör | `run_tests.py` grubu |
|---|---|---|---|
| Birim (C++) | GoogleTest, ctest | `core/*/tests` | `cpp` |
| Çözücü tümleştirme | pytest, derlenmiş `rka_solve` | `tests/integration` | `integration` |
| Sunucu | pytest | `backend/tests` | `backend`, `backend-real` |
| Kitaplık | pytest | `python/tests` | `python` |
| Vekil model | pytest, PyTorch | `surrogate/tests` | `surrogate` |
| Kurulum aracı | pytest | `tools/rka/tests` | `rka` |
| Masaüstü | pytest | `desktop/tests` | `desktop` |
| Sürüm araçları | pytest | `tools/release/tests` | `release` |
| Arayüz | vitest | `frontend/src` | `frontend` |
| Kurulu uygulama | GitHub Actions adımları | `.github/workflows` | (rapora girmez) |

## 3. Ortam ve çalıştırma

```bash
export PYTHONPATH=$PWD:$PWD/python:$PWD/surrogate
export RKA_SOLVER_PATH=/yol/rka_solve
python3 tools/run_tests.py --cpp-build build/ci cpp integration backend backend-real python surrogate rka desktop release frontend
python3 tools/release/make_str.py test-results --out test-results/STR.md
```

Her grup ayrı bir süreçte koşar; sonuçlar `test-results/` altında JUnit XML ve grup başına bir JSON (sürüm, commit,
tarih, makine, paket sürümleri) olarak kalır. Sürekli tümleştirme tanımı `.github/workflows/ci.yml` dosyasındadır.

## 4. Geçme ve kalma ölçütleri

- Bir grup, hiçbir testi başarısız değilse **geçer**.
- Sürüm için: bütün gruplar aynı temiz (kaydedilmemiş değişiklik olmayan) commit üzerinde koşmuş ve geçmiş olmalı;
  `check_trace.py --check`, `check_docs.py` ve `check_manual.py` hatasız olmalı.
- Başarısız test, düzeltilmeden ya da yazılı bir sapma kararı olmadan sürüm yapılmaz. Testi silmek ya da gevşetmek
  düzeltme değildir.

## 5. Atlanan testler

Bazı testler gerekli araç yoksa atlanır (PyTorch, Gmsh, derlenmiş çözücü, SSH sunucusu, ekran kartı). **Atlanan test
geçmiş sayılmaz.** Test raporu atlanan her testi nedeniyle birlikte listeler ve ona bağlı gereksinimi `eksik` ya da
`koşulmadı` gösterir. Sürüm onayında atlanan testler tek tek gözden geçirilir ve kabul gerekçesi yazılır.

## 6. Test edilmeyenler ve riski

| Konu | Risk |
|---|---|
| Gerçek Windows bilgisayarında kurulum ve kullanım | müşteri makinesinde kurulum başarısız olabilir |
| NVIDIA kartıyla eğitim ve tahmin | sürücü ya da bellek sorunları görünmemiştir |
| Kiralık GPU sunucusu ve gerçek küme | ağ, izin ve paket farkları görünmemiştir |
| Gerçek Google hesabıyla Drive bağlantısı | oturum açma adımları değişmiş olabilir |
| Büyük problemler (yaklaşık 1 milyon bilinmeyen) | yalnız tek bir eski koşu vardır |
| Ölçüm verisine karşı kapsamlı doğrulama | bkz. [DOGRULAMA.md](DOGRULAMA.md), "Eksikler" |
| Kullanılabilirlik ve erişilebilirlik | resmi bir değerlendirme yapılmadı |
| Uzun süreli kararlılık ve yük | test yok |

## 7. Rol ve kayıtlar

| Rol | Kişi |
|---|---|
| Test sorumlusu | |
| Onaylayan | |

Kayıtlar: sürüm başına `test-results/` klasörünün tamamı ve üretilen STR, sürüm tanımıyla (SVD) birlikte saklanır.

## Ek A. Müşteri kabul testi

Kurulu sürüm üzerinde, müşteri temsilcisiyle birlikte yapılır. Sonuç ve imza alanları test sırasında doldurulur.

Sürüm: ............ Makine: ............ Tarih: ............

| No | Adım | Beklenen sonuç | Sonuç (geçti / kaldı) | Not |
|---|---|---|---|---|
| 1 | Uygulamayı başlatın, sağ üst menüden sürüm numarasını okuyun | pencere açılır; sürüm, teslim edilen sürüm tanımındaki ile aynıdır; **Çözücü yok** uyarısı yoktur | | |
| 2 | 1 m yarıçaplı küre, 300 MHz, λ/10 ([kullanım kılavuzu](../KULLANIM_KILAVUZU.md), bölüm 4) | iş tamamlanır; Mie ile RMS fark 0,5 dB'den küçük | | |
| 3 | Müşterinin verdiği bir STEP dosyasını yükleyin | ağ üretilir; ölçüler m cinsinden doğrudur; CAD raporu kusurları yazar | | |
| 4 | Aynı geometride bir analiz başlatıp **İptal et** | iş **İptal edildi** olur; sonuç dosyası oluşmaz | | |
| 5 | Sonuçtan **CSV indir**, **HDF5 indir** | dosyalar açılır; CSV değerleri grafikle aynıdır | | |
| 6 | Teslim edilen veri setinde bir tasarımı **Aç**, model tahminiyle karşılaştırın | iki eğri yan yana görünür; fark, teslim edilen doğruluk tablosuyla tutarlıdır | | |
| 7 | **Optimizasyon** sayfasında kısa bir arama yapıp en iyi adayı **Çözücüyle doğrula** | model ve çözücü değerleri yan yana görünür | | |
| 8 | Bir analiz sürerken uygulamayı kapatıp yeniden açın | iş listesi korunur; süren iş bulunur ve tamamlanır | | |
| 9 | İngilizce arayüze geçin | sayfa adları ve iletiler İngilizce olur | | |
| 10 | Uygulamayı kaldırın | program kaldırılır; veri klasörü yerinde kalır | | |

Adım 6 ve 7 için teslimatta bir veri seti ve eğitilmiş model gerekir.

| | Ad | İmza | Tarih |
|---|---|---|---|
| Tedarikçi | | | |
| Müşteri | | | |
