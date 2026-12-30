> **Örnek.** Bu dosya `tools/release/make_str.py` çıktısının bir örneğidir: geliştirme makinesinde yapılan bir koşudan
> üretilmiştir ve bir sürümün test raporu değildir.

# Yazılım test raporu (STR)

| Doküman kodu | STR |
|---|---|
| Ürün sürümü | 0.2.0 |
| Commit | 2cfae6003f0dff10d9178c13798e46181b01c1ee (kaydedilmemiş değişikliklerle), 2cfed0e4422fe8a1ca8add82bd0e606a1f02b0e1, dc738770afec18e28b79e4603180219dd8474b68 (kaydedilmemiş değişikliklerle), dd1e9dbc6d2fd06170a89d19af275304a1288538 (kaydedilmemiş değişikliklerle) |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | `tools/release/make_str.py` (test sonuç dosyalarından üretilir) |
| Onaylayan | |

**Uyarı: sonuçlar farklı commitlerden; bu rapor bir sürümün kanıtı olamaz.**

**Uyarı: kaydedilmemiş değişiklik varken koşulmuş; bu rapor bir sürümün kanıtı olamaz.**

## Test grupları

| Grup | Tarih (UTC) | Makine | Durum | Geçen | Kalan | Atlanan |
|---|---|---|---|---|---|---|
| backend | 2026-12-30 16:18 | Linux x86_64, 4 CPU, Python 3.13.18 | geçti | 279 | 0 | 3 |
| backend-real | 2026-12-30 16:23 | Linux x86_64, 4 CPU, Python 3.13.18 | geçti | 2 | 0 | 0 |
| integration | 2026-12-30 16:39 | Linux x86_64, 4 CPU, Python 3.13.18 | geçti | 52 | 0 | 0 |
| python | 2026-12-30 16:23 | Linux x86_64, 4 CPU, Python 3.13.18 | geçti | 204 | 0 | 0 |

Bu raporda sonucu olmayan gruplar (koşulmadı sayılır): surrogate, rka, desktop, release, frontend, cpp.

## Gereksinimler

`geçti`: bağlı testlerin hepsi koştu ve geçti. `eksik`: bir kısmı atlandı ya da koşulmadı. `KALDI`: en az
bir test başarısız. Gereksinim durumu (`karşılandı` vb.) requirements.csv'den alınır.

Toplam: 3 belge kanıtı, 11 eksik, 30 geçti, 7 koşulmadı, 2 koşulmadı (CI adımı), 4 test yok.

| Kimlik | Gereksinim | Durum | Bu koşuda |
|---|---|---|---|
| SOL-01 | PEC küre (ka yaklaşık 3, λ/10 ağ) monostatik eş polarizasyon sonucu Mie serisinden en çok 0,5 dB sapar | karşılandı | eksik |
| SOL-02 | PEC küre bistatik sonucu Mie serisinden RMS 0,4 dB ve en çok 1,2 dB sapar | karşılandı | geçti |
| SOL-03 | EFIE, MFIE ve CFIE seçilebilir, otomatik seçim kapalı yüzeyde CFIE kullanır | karşılandı | geçti |
| SOL-04 | Açık yüzey EFIE ile çözülür, levha için yan bakış sonucu fiziksel optikten en çok 1 dB sapar | karşılandı | geçti |
| SOL-05 | Yinelemeli çözüm doğrudan çözümle aynı sonucu verir | karşılandı | eksik |
| SOL-06 | Aynı ağda çok sayıda uyarım blok çözücüyle tek tek çözümle aynı sonucu verir | karşılandı | eksik |
| SOL-07 | MLFMA sonucu aynı ağda yoğun MoM ve Mie ile uyuşur | karşılandı | eksik |
| SOL-08 | Yaklaşık 1 milyon bilinmeyenli PEC küre 12 GB bellek altında çözülür | kısmen | belge kanıtı |
| SOL-09 | Geçersiz girdi bir ileti ve çıkış koduyla reddedilir | karşılandı | geçti |
| SOL-10 | İptal edilen çözüm yarım sonuç dosyası bırakmaz | karşılandı | geçti |
| SOL-11 | Çözücü ilerlemeyi satır başına bir JSON olayıyla bildirir | karşılandı | eksik |
| SOL-12 | Sonuç dosyası sözleşmedeki HDF5 yapısındadır | karşılandı | eksik |
| SOL-13 | Açı ve uyarım sıralaması sözleşmedeki gibidir | karşılandı | eksik |
| SOL-14 | Kenar (RWG) tanımları ve akım katsayıları istenince üçgen ağla tutarlı yazılır | karşılandı | geçti |
| GEO-01 | MSH, STL ve OBJ üçgen ağları okunur | karşılandı | eksik |
| GEO-02 | STEP ve IGES dosyaları okunur, onarılır, metreye çevrilir ve ağlanır | karşılandı | geçti |
| GEO-03 | Kapalı olmayan yüzey bildirilir ve CFIE yerine EFIE seçilir | karşılandı | geçti |
| GEO-04 | Hazır şekiller (küre, levha, küp, silindir, ogive, çift ogive, badem, koni-küre) üretilir | karşılandı | geçti |
| GEO-05 | Seçilen frekans için ağ yeterliliği, bilinmeyen sayısı ve bellek tahmini gösterilir | karşılandı | geçti |
| GEO-06 | CAD işleme arka planda yürür, arayüz beklemez ve yarım kalan iş yeniden açılışta işaretlenir | karşılandı | geçti |
| JOB-01 | İşler kuyruğa alınır ve sırayla çalışır | karşılandı | geçti |
| JOB-02 | Çalışan iş kullanıcı tarafından iptal edilebilir | karşılandı | geçti |
| JOB-03 | Sunucu beklenmedik kapanırsa süren çözüm yeniden bulunur | karşılandı | geçti |
| JOB-04 | Çözücü programı yoksa uygulama açılır, çözüm başlatılamaz ve yerine başka sonuç üretilmez | karşılandı | geçti |
| JOB-05 | Çözüm SSH ile tanımlı başka bir makinede çalıştırılabilir | kısmen | geçti |
| RES-01 | RCS eğrisi Kartezyen ya da kutupsal çizilir, küre için Mie referansıyla karşılaştırılır ve CSV ya da PNG olarak alınır | karşılandı | eksik |
| RES-02 | RCS dBsm olarak gösterilir, σpq için p alıcı q verici polarizasyonudur | karşılandı | koşulmadı |
| DAT-01 | Veri seti dosyası sözleşmedeki yapıdadır ve yeniden okunabilir | karşılandı | geçti |
| DAT-02 | Aynı tasarımın birden çok dosyadaki etiketleri tanımlı kurala göre birleştirilir | karşılandı | geçti |
| DAT-03 | Kullanıcı bilgisayardaki klasörleri veri kaynağı olarak ekleyebilir, liste yeniden açılışta korunur | karşılandı | geçti |
| DAT-04 | Google Drive dosyaları seçilerek indirilir ve bozuk indirme tutulmaz (yalnız taklit Google ile sınandı) | kısmen | geçti |
| DAT-05 | Kendi geometrilerinden veri seti hazırlama yolu belgelidir | kısmen | belge kanıtı |
| ML-01 | Modelin uzak alan hesabı çözücününkiyle aynıdır | karşılandı | koşulmadı |
| ML-02 | Doğrulamaya ayrılan tasarımlar eğitimde kullanılmaz ve ayrım her koşuda aynıdır | karşılandı | geçti |
| ML-03 | Eğitim durdurulabilir ve kaldığı yerden sürdürülebilir | karşılandı | geçti |
| ML-04 | Eğitim sonunda test tasarımlarında RCS ve akım hatası raporlanır | karşılandı | eksik |
| ML-05 | Eğitim ayarları veri setine ve donanıma göre önerilir, kullanıcının yazdığı değer korunur | karşılandı | geçti |
| ML-06 | Model tahmini çözücü sonucuyla aynı ekranda karşılaştırılabilir | karşılandı | eksik |
| ML-07 | Model tahmin doğruluğu sürüm için bağımsız olarak doğrulanır | doğrulanmadı | test yok |
| OPT-01 | Arama tanımlanan kısıtlara uyar | karşılandı | geçti |
| OPT-02 | Seçilen adaylar çözücüyle doğrulanabilir | karşılandı | geçti |
| OPT-03 | Aynı tohumla arama aynı sonucu verir | karşılandı | geçti |
| UI-01 | Arayüz Türkçe ve İngilizce kullanılır | karşılandı | koşulmadı |
| UI-02 | Kullanım kılavuzundaki arayüz adları uygulamadaki adlardır | karşılandı | belge kanıtı |
| UI-03 | Geçersiz sayı girişi alan üzerinde belirtilir, ondalık virgül kabul edilir | karşılandı | koşulmadı |
| SEC-01 | Başka bir bilgisayardan erişim anahtar ister | karşılandı | geçti |
| SEC-02 | Sunucu anahtarsız olarak ağa açık bir adreste başlamaz | karşılandı | geçti |
| SEC-03 | Uzak hedeflerle dosya alışverişinde düşmanca dosya adları zarar veremez | karşılandı | geçti |
| DSK-01 | Masaüstü uygulaması kendi sunucusunu yalnız bu bilgisayarda ve erişim anahtarıyla çalıştırır | karşılandı | koşulmadı |
| DSK-02 | Masaüstü uygulaması SSH ile bir sunucuya kurulup bağlanır (gerçek kiralık sunucuda denenmedi) | kısmen | koşulmadı |
| DSK-03 | Windows kurucusu gerçek bir Windows bilgisayarda kurulur ve çalışır | doğrulanmadı | koşulmadı (CI adımı) |
| OPS-01 | Bilgisayar denetlenir, uygulama tek komutla başlatılır ve durdurulur | karşılandı | koşulmadı |
| OPS-02 | Konteyner internetsiz ve salt okunur çalışır | kısmen | koşulmadı (CI adımı) |
| OPS-03 | Windows WSL2 ve Docker Desktop ile kurulum çalışır | doğrulanmadı | test yok |
| OPS-04 | NVIDIA kartıyla konteyner ve masaüstü kurulumu çalışır | doğrulanmadı | test yok |
| OPS-05 | Gerçek bir kümede Apptainer ile çalışır | doğrulanmadı | test yok |
| OPS-06 | Ürün sürümü tek dosyada tutulur ve her bileşen aynı sürümü söyler | karşılandı | geçti |

## Başarısız testler

Yok.

## Atlanan testler

- backend: `backend.tests.test_demo :: test_predict_real_mini_run` (set RKA_DEMO_MINI_SHARD / RKA_DEMO_MINI_RUN to a real shard and its trained run)
- backend: `backend.tests.test_real_solver :: test_real_solver_sphere_matches_mie` (opt-in: run with `-m real_solver`)
- backend: `backend.tests.test_solver_binary :: test_check_real_solver` (opt-in: run with `-m real_solver`)
