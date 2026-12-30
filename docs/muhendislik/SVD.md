<!-- Örnek çıktı: bir sürümün kaydı değildir. -->

> **Örnek.** Bu dosya `tools/release/make_svd.py` çıktısının bir örneğidir, bir teslimatın sürüm tanımı değildir.

# Sürüm tanımı (SVD)

| Doküman kodu | SVD |
|---|---|
| Ürün | Crest Studio |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | `tools/release/make_svd.py` |
| Onaylayan | |

## Kaynak

| Konu | Değer |
|---|---|
| Commit | `af94bb67ebf314955dc4ea34ddea40a1c5ef1a69` |
| Kaydedilmemiş değişiklik | yok |
| Depoda olmayan dosya | 1 |
| İzlenen dosya sayısı | 669 |
| Dosya listesinin SHA-256 özeti (`git ls-files -s`) | `970cbecfb2a759be452bf2302114342f898c12c524c43300fba9128b43ccef1b` |

## Veri biçimi numaraları

| Biçim | Numara |
|---|---|
| sonuç dosyası (rka-result) | 1 |
| veri seti (rka-surrogate) | 1 |
| tek dosyalık veri seti | 1 |

## Bağımlılık dosyaları

| Dosya | SHA-256 |
|---|---|
| `backend/requirements.txt` | `8e409840e847975385a3938a3298a995f34de8f809256bd115ce43801ad7e5e9` |
| `python/pyproject.toml` | `45f322e9c7b81c130b11f249f75f898c439682c60ac7d4940b729ffba91cdb46` |
| `surrogate/pyproject.toml` | `74d644f09c5c26d4fd430256998e58b0d811728d3af19648093645fa29cc6b30` |
| `tools/rka/pyproject.toml` | `a5f0c791bdc47d4366cdf88ede483e2894686027ef125647856c8910dc8a8244` |
| `frontend/package.json` | `098324619a0c808e87f13e9a55ad04fc5b8b62d2fb54a5cd37d8347133506364` |
| `frontend/package-lock.json` | `66a136b56d7e44ea32cb76127e4472da5bb2dec7c7320bbf5e758d567b5a2605` |
| `Dockerfile` | `a11173604e78cbf8b04837b564c5879d97c4e7a405da9074aa1b062ae73edd59` |
| `desktop/packaging/components.txt` | `06b98662869cd8291701d1da44e23c1d3b8d7d6164dc6e6e51ee66b18a7f24d6` |
| `CMakeLists.txt` | `fd3dc57a94bc651ab2e4f8b56ccfbe9bf665335ea15d6d920d2c3963d9170d68` |

## Derleme ortamı (bu belgenin üretildiği makine)

| Konu | Değer |
|---|---|
| Sistem | Linux x86_64 |
| Python | 3.13.18 |
| C++ derleyicisi | c++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 |
| CMake | cmake version 3.28.3 |
| Çözücü sürümü | rka_solve 0.2.0 |

## Bilinen sorunlar

| Kimlik | Sorun | Not |
|---|---|---|
| BS-01 | Windows masaüstü uygulaması gerçek bir Windows bilgisayarında denenmedi | ilk kurulumu tedarikçiyle birlikte yapın |
| BS-02 | NVIDIA kartıyla eğitim ve tahmin gerçek donanımda denenmedi | işlemciyle çalışır |
| BS-05 | Google Drive bağlantısı gerçek bir Google hesabıyla denenmedi; Docker konteynerinde kurulamaz | dosyaları indirip klasör ekleyin |
| BS-06 | `.hdf5` uzantılı veri seti dosyaları listede görünmez | uzantıyı `.h5` yapın |
| BS-07 | RWG tanımları web arayüzünden istenemez | API ya da çözücü komut satırını kullanın |
| BS-11 | Vekil modelin ağı tasarımdan tasarıma değişen ailelerdeki davranışı sınırlı sınandı | sonuçları çözücüyle doğrulayın |
| BS-12 | Bağımlılık sürümleri tam kilitli değil; aynı kaynaktan iki kurulum farklı paket sürümleri alabilir | sürüm tanımındaki paket listesini saklayın |
