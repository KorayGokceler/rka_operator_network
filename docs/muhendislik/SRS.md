# Yazılım gereksinim belirtimi (SRS)

| Doküman kodu | SRS |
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

**Bu belge ürün yazıldıktan sonra, ürünün bugünkü davranışından çıkarılmıştır.** Gereksinimler geliştirme boyunca
yönetilmemiştir; hedef değer eklenmemiş, yalnız koddan ve testlerden gösterilebilen davranış yazılmıştır. Belge yapısı
ISO/IEC/IEEE 29148 ana başlıklarıyla uyumlu olacak biçimde düzenlenmiştir; bu bir uygunluk beyanı değildir.

Gereksinim listesi tek bir dosyadadır: [requirements.csv](requirements.csv). Koda ve teste bağlantı:
[RTM.md](RTM.md) (kendiliğinden üretilir).

## 1. Kapsam ve amaçlanan kullanım

Crest Studio, mükemmel iletken (PEC) cisimlerin radar kesit alanını yüzey integral denklemiyle hesaplayan, bir tasarım
ailesinin sonuçlarından tahmin modeli eğiten ve bu modelle tasarım araması yapan bir yazılımdır.

**Amaçlanan kullanım:** çevrim dışı mühendislik analizi. Kullanıcı RCS analizi bilen bir mühendistir; sonuçları kendi
ölçütleriyle değerlendirir.

**Amaçlanmayan kullanım:** güvenlik, belgelendirme ya da kabul kararının tek dayanağı olmak; gerçek zamanlı ya da
güvenlik açısından kritik sistemlerin içinde çalışmak.

## 2. Kullanıcılar ve işletim ortamı

| Konu | Açıklama |
|---|---|
| Kullanıcı | tek kullanıcı ya da aynı erişim anahtarını paylaşan küçük bir ekip; rol ayrımı yoktur |
| İşletim sistemi | Linux x86-64 (konteyner); Windows 10/11 x64 (masaüstü uygulaması, gerçek bilgisayarda denenmedi); Windows WSL2 (denenmedi) |
| İşlemci | x86-64-v3 (AVX2, FMA) |
| Grafik kartı | isteğe bağlı; NVIDIA CUDA ile model eğitimi ve tahmini (gerçek kartta denenmedi) |
| Arayüz | tarayıcı ya da masaüstü penceresi; Türkçe ve İngilizce |
| Ağ | çalışma için internet gerekmez; kurulum ve Google Drive bağlantısı için gerekir |

Kurulum yollarının denenme durumu: [../KURULUM.md](../KURULUM.md).

## 3. Gereksinimler

Kimlikler [requirements.csv](requirements.csv) içindedir.

| Grup | Önek | Konu |
|---|---|---|
| İşlevsel: çözücü | SOL | formülasyonlar, yöntemler, girdi denetimi, iptal, olaylar |
| İşlevsel: geometri | GEO | dosya biçimleri, CAD işleme, hazır şekiller, ağ yeterliliği |
| İşlevsel: iş yönetimi | JOB | kuyruk, iptal, kurtarma, uzak hedef |
| İşlevsel: sonuçlar | RES | gösterim, dışa aktarma, tanımlar |
| Veri | DAT | veri seti biçimi, birleştirme, kaynaklar |
| İşlevsel: model | ML | eğitim, değerlendirme, tahmin |
| İşlevsel: optimizasyon | OPT | kısıtlar, doğrulama, yinelenebilirlik |
| Kullanılabilirlik | UI | dil, adlar, girdi denetimi |
| Güvenlik | SEC | erişim anahtarı, ağ, dosya adları |
| Masaüstü | DSK | yerel sunucu, SSH bağlantısı, kurucu |
| Kurulum ve sürüm | OPS | kurulum yolları, sürüm numarası |

Arayüz gereksinimleri sözleşme belgelerinde tanımlıdır ve oradan yönetilir:
[çözücü komut satırı](../contracts/solver_cli.md), [sonuç dosyası](../contracts/result_hdf5.md),
[veri seti](../contracts/surrogate_dataset.md), [REST API](../contracts/rest_api.md). Fiziksel tanımlar (birimler, açı ve
polarizasyon, zaman uyumu): [../CONVENTIONS.md](../CONVENTIONS.md). Arayüzlerin dizini: [IRS.md](IRS.md).

Başarım gereksinimi olarak yalnız ölçülmüş bir durum yazılmıştır (SOL-08). Süre ve bellek bilgisayara ve probleme bağlı
olduğundan sınır değer verilmemiştir.

## 4. Kısıtlar

- Yalnız PEC yüzeyler; dielektrik, kaplama ve soğurucu malzeme yoktur.
- Cisim serbest uzaydadır; yer ve deniz yüzeyi yoktur.
- Vekil model yalnız eğitildiği aile, frekans aralığı ve açı kesitinde anlamlıdır.
- Tasarım ve optimizasyon sayfaları yalnız ürünle gelen parametrik aileleri destekler.
- Geometri işleme Gmsh kitaplığına dayanır (GPL); masaüstü kurulumunda ayrı bir bileşen olarak indirilir.

## 5. Doğrulama yöntemleri ve durum

| Kod | Yöntem | Kanıt |
|---|---|---|
| T | test | otomatik test (pytest, gtest, vitest) ya da sürekli tümleştirme adımı |
| A | analiz | ölçüm ya da hesap çalışması, belge olarak |
| D | gösterim | çalışan üründe elle gösterme |
| I | inceleme | belge ya da kod incelemesi |

Durum: **karşılandı** (test ya da kanıt var), **kısmen** (kanıtın kapsamı gereksinimden dar; ör. gerçek donanım yerine
taklit), **doğrulanmadı** (kanıt yok). Durum sütunu bir test koşusunun sonucu değildir; sonuçlar test raporundadır
([STP.md](STP.md)).

## 6. Bilinen açıklar

`doğrulanmadı` satırları müşteri öncesinde kapatılacak ya da sözleşmede kapsam dışı yazılacaktır. Ürünün bilinen
sorunları: [../../CHANGELOG.md](../../CHANGELOG.md).
