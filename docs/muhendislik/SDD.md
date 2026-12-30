# Yazılım tasarım tanımı (SDD)

| Doküman kodu | SDD |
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

Arayüzler: [IRS.md](IRS.md). Ayrıntılar modüllerin kendi README dosyalarındadır; burada yinelenmez.

## 1. Bağlam

```
 Kullanıcı ── tarayıcı / masaüstü penceresi ──HTTP + WebSocket──> Sunucu (FastAPI)
                                                                   │ ayrı süreçler
                        ┌──────────────────┬──────────────────────┼─────────────────────┐
                   rka_solve (C++)    geometri işçisi        eğitim işçisi       SSH ile uzak makine
                        │                (Gmsh)                (PyTorch)          (rka_solve)
                        └──────────────── veri klasörü (JSON, HDF5, ağ dosyaları) ────────────────┘
 İsteğe bağlı dış bağlantı: Google Drive (yalnız kullanıcının seçtiği dosyalar)
```

## 2. Bileşenler

| Bileşen | Klasör | Sorumluluk |
|---|---|---|
| Çözücü çekirdeği | `core/common`, `core/geometry`, `core/quadrature`, `core/mom`, `core/mlfma`, `core/solver`, `core/io` | ağ okuma ve RWG, matris elemanları, MoM, MLFMA, yinelemeli çözücüler, girdi/çıktı |
| Çözücü programı | `apps/rka_solve` ([README](../../apps/rka_solve/README.md)) | `job.json` okur, JSON satırı olayları yazar, `result.h5` üretir |
| Kitaplık | `python/rka_py` | hazır şekiller ve parametrik aileler, CAD içe aktarma, analitik çözümler, veri seti üretimi, HDF5 okuma |
| Vekil model | `surrogate/rka_surrogate` ([README](../../surrogate/README.md)) | veri okuma, model, eğitim, değerlendirme, uzak alan |
| Sunucu | `backend/app` ([README](../../backend/README.md)) | REST ve WebSocket, iş kuyruğu, geometri işleri, veri kaynakları, eğitim, tasarım, optimizasyon |
| Hesap hedefleri | `backend/app/targets` | çözümü bu makinede ya da SSH ile başka makinede başlatma ve izleme |
| Web arayüzü | `frontend/src` | sayfalar, grafikler, 3B görünüm, Türkçe ve İngilizce metinler |
| Masaüstü | `desktop/crest_desktop` | pencere, yerel sunucu, SSH sunucusuna kurulum ve tünel |
| Kurulum | `tools/rka`, `Dockerfile` | makineyi denetleme, konteyner başlatma ve durdurma |
| Sürüm araçları | `tools/release`, `tools/run_tests.py` | testler, izlenebilirlik, test raporu, sürüm tanımı |
| Küme betikleri | `cluster/truba` | veri seti üretimini kümede koşturma (ürünün kurulu parçası değildir) |

## 3. Süreçler

| Süreç | Başlatan | Ömür | Durum nerede |
|---|---|---|---|
| Sunucu | kullanıcı, masaüstü uygulaması ya da konteyner | uygulama açıkken | veri klasörü |
| `rka_solve` | sunucu (iş kuyruğu; aynı anda varsayılan bir iş) | bir iş | iş klasörü (`events.jsonl`, `result.h5`) |
| Geometri işçisi | sunucu | bir geometri | geometri klasörü |
| Eğitim işçisi | sunucu | bir eğitim; sunucudan bağımsız sürer | eğitim klasörü (`status.json`, kayıtlar) |
| Uzak çözüm | sunucu, SSH ile | bir iş | uzak makinede iş klasörü |

## 4. Dört ana veri akışı

1. **Analiz:** geometri yükleme ya da üretme → geometri işçisi ağı hazırlar → kullanıcı iş açar → sunucu `job.json`
   yazar ve `rka_solve` başlatır → olaylar WebSocket ile arayüze → `result.h5` → sunucu grafiklere dilim verir.
2. **Eğitim:** veri seti dosyaları (HDF5) kataloğa alınır → kullanıcı ayarları seçer → eğitim işçisi modeli eğitir,
   kayıt ve ölçüm yazar → test tasarımlarında değerlendirme.
3. **Tasarım:** parametre değişir → taban ağ biçim değiştirir ya da yeniden ağlanır → model yüzey akımını tahmin eder →
   uzak alan ve RCS hesaplanır.
4. **Optimizasyon:** genetik algoritma parametre önerir → model değerlendirir → seçilen adaylar `rka_solve` ile
   doğrulanır.

## 5. Kalıcı veri

Her şey tek bir **veri klasöründe** dosya olarak durur (`geometries/`, `jobs/`, `datasets/`, `models/`; yapı
`backend/app/storage.py`). Veritabanı sunucusu yoktur; yedek, klasörün kopyasıdır.

## 6. Hata ele alma

- Çözücü her başarısız çıkıştan önce bir hata olayı yazar ve anlamlı bir çıkış kodu verir
  ([çıkış kodları](../../apps/rka_solve/README.md)); sunucu bunu işin hatası olarak gösterir.
- Sonuç dosyası geçici adla yazılır; iptalde yarım dosya kalmaz.
- Sunucu yeniden başladığında süren çözümleri ve eğitimleri süreç kimliği ve başlangıç zamanıyla yeniden bulur; bulamadığını
  yarıda kesilmiş olarak işaretler.
- Çözücü programı yoksa işler başlatılamaz; yerine başka sonuç üretilmez.

## 7. Yerleştirme

| Biçim | İçerik |
|---|---|
| Windows kurucusu | taşınabilir Python, sunucu, arayüz, Windows ve Linux için derlenmiş çözücü; Gmsh ve CUDA desteği kurulumda indirilir |
| Konteyner imajı | çözücü, sunucu, arayüz, Python paketleri |
| GPU sunucusu | masaüstü uygulaması kendini SSH ile kopyalar, Python ortamı kurar, yalnız `127.0.0.1` üzerinde çalışır |

## 8. Tasarım kararları

| Karar | Neden |
|---|---|
| Çözücü ayrı bir süreç, sözleşme dosya ve JSON satırı | sunucu çökse ya da iş iptal edilse birbirini etkilemez; çözücü tek başına da kullanılır; uzak makinede aynı sözleşme |
| Sonuç ve veri setleri HDF5 | büyük diziler, parça okuma, dil bağımsız |
| N 15 000 üstünde MLFMA | altında yoğun matris daha hızlı ve basit; üstünde bellek N² ile büyür |
| Kapalı yüzeyde CFIE, açıkta EFIE | CFIE iç rezonanslardan etkilenmez ve daha hızlı yakınsar, kapalı yüzey ister |
| Sunucu varsayılan olarak yalnız `127.0.0.1`, başka bilgisayardan anahtarla | tek kullanıcılı mühendislik aracı; ağa açmak bilinçli bir adım olmalı |
| Geometri ve eğitim ayrı süreçlerde | Gmsh ve PyTorch'un çökmesi ya da belleği sunucuyu düşürmez |

## 9. Bilinen tasarım sınırları

Tek erişim anahtarı ve rol ayrımı yok; aynı veri klasörünü iki sunucunun paylaşması desteklenmez; PEC dışında malzeme yok.
