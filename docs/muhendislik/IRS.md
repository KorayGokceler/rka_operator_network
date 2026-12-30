# Arayüz gereksinimleri ve tanımları dizini (IRS)

| Doküman kodu | IRS |
|---|---|
| Revizyon | A |
| Tarih | 2026-12-30 |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | Ürün geliştirme ekibi |
| Onaylayan | |

| Revizyon | Tarih | Değişiklik |
|---|---|---|
| A | 2026-12-30 | İlk yazım, mevcut koddan |

Bu belge dizindir: her arayüzün tanımı tek bir yerdedir ve orada yönetilir. Sözleşme değişikliği kuralı:
[CMP.md](CMP.md), "Değişiklik denetimi".

## Dizin

| No | Arayüz | Taraflar | Tanım | Sürüm numarası | Sahibi (klasör) |
|---|---|---|---|---|---|
| IF-01 | REST API | arayüz ↔ sunucu | [rest_api.md](../contracts/rest_api.md), [openapi.json](../contracts/openapi.json) | ürün sürümü | `backend/app/routers` |
| IF-02 | WebSocket iş olayları | sunucu → arayüz | [rest_api.md](../contracts/rest_api.md) | ürün sürümü | `backend/app/routers` |
| IF-03 | Çözücü komut satırı, `job.json`, olaylar, çıkış kodları | sunucu, kullanıcı ↔ `rka_solve` | [solver_cli.md](../contracts/solver_cli.md), [apps/rka_solve/README.md](../../apps/rka_solve/README.md) | ürün sürümü (`rka_solve --version`) | `apps/rka_solve` |
| IF-04 | Sonuç dosyası (HDF5, `rka-result`) | çözücü → sunucu, kullanıcı | [result_hdf5.md](../contracts/result_hdf5.md) | `format_version` 1 | `core/io`, `python/rka_py/io` |
| IF-05 | Veri seti dosyası (HDF5, `rka-surrogate`) | veri üretimi, kullanıcı → eğitim, sunucu | [surrogate_dataset.md](../contracts/surrogate_dataset.md), [VERI_SETI_HAZIRLAMA.md](../VERI_SETI_HAZIRLAMA.md) | `format_version` 1 | `python/rka_py/datagen` |
| IF-06 | CAD ve ağ dosyaları (STEP, IGES, MSH, STL, OBJ) | kullanıcı → sunucu | [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md), [rest_api.md](../contracts/rest_api.md) | ilgili standartlar; MSH 2.2 ve 4.x (ASCII) | `python/rka_py/geometry`, `core/geometry` |
| IF-07 | Fizik tanımları (birim, açı, polarizasyon, zaman uyumu) | bütün bileşenler | [CONVENTIONS.md](../CONVENTIONS.md) | ürün sürümü | `docs` |
| IF-08 | SSH hesap hedefi | sunucu → uzak makine | [HESAP_HEDEFLERI.md](../HESAP_HEDEFLERI.md) | ürün sürümü | `backend/app/targets` |
| IF-09 | Masaüstü uygulamasının sunucuya kurulumu | masaüstü → Ubuntu sunucu (SSH) | `desktop/crest_desktop/remote.sh`, [KURULUM.md](../KURULUM.md) | ürün sürümü | `desktop` |
| IF-10 | Google Drive (OAuth masaüstü istemcisi, `drive.file`) | sunucu ↔ Google | `backend/app/drive.py`, [KURULUM.md](../KURULUM.md) | Google Drive API v3 | `backend/app` |
| IF-11 | Komut satırı kurulum aracı `rka` | kullanıcı → konteyner | `tools/rka/rka_cli/cli.py`, [KURULUM.md](../KURULUM.md) | ürün sürümü | `tools/rka` |
| IF-12 | Ortam değişkenleri | kurulum → sunucu | aşağıdaki tablo | ürün sürümü | `backend/app/settings.py` |

## Başlıca ortam değişkenleri

| Değişken | Anlamı |
|---|---|
| `RKA_DATA_DIR` | veri klasörü |
| `RKA_SOLVER_PATH` | `rka_solve` programının yolu |
| `RKA_HOST`, `RKA_PORT` | dinlenen adres ve kapı (varsayılan `127.0.0.1`, 8000) |
| `RKA_TUNNEL_TOKEN`, `RKA_REQUIRE_TOKEN` | erişim anahtarı; anahtarsız başlamayı engelleme |
| `RKA_DATASET_DIRS`, `RKA_MODEL_DIRS`, `RKA_EXPORT_DIR` | veri seti, model ve dışa aktarma klasörleri |
| `RKA_MAX_JOBS`, `RKA_THREADS`, `RKA_MAX_UPLOAD_MB` | aynı anda iş sayısı, iş başına iş parçacığı, dosya boyutu sınırı |
| `RKA_SURROGATE_DEVICE` | model tahmini için `cpu` ya da `cuda` |
| `RKA_TARGETS_FILE` | SSH hesap hedeflerinin tanım dosyası |
| `RKA_GOOGLE_CLIENT` | Google istemci dosyasının yolu |
