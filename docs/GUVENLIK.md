# Crest Studio güvenlik açıklaması

Bu belge uygulamanın neyi nasıl koruduğunu, verinin nereye gittiğini ve neyi **korumadığını** anlatır. Geliştirmede
OWASP ASVS 5.0.0 ve NIST SSDF (SP 800-218) başvuru olarak kullanılmıştır; bunlara ya da başka bir standarda uygunluk
veya belgelendirme iddiası yoktur. Açık maddeler "Bilinen sınırlar" bölümündedir.

## Çalışma biçimleri

| Biçim | Kim erişir | Koruma |
|---|---|---|
| `python -m backend` (varsayılan) | yalnız bu bilgisayar (127.0.0.1) | anahtar istenmez; ad ve kaynak denetimi |
| Ağa açık sunucu | anahtarı bilenler | `RKA_TUNNEL_TOKEN` zorunlu (`RKA_ALLOW_NO_TOKEN=1` ile kaldırılmadıkça) |
| Masaüstü uygulaması | uygulama penceresi | her açılışta rastgele anahtar, yalnız 127.0.0.1 |
| Konteyner (`rka up`, `compose.yaml`) | bu bilgisayar, anahtarla | yeteneksiz, yeni ayrıcalıksız, salt okunur imaj |
| Uzak sunucu (masaüstünden SSH ile) | SSH hesabının sahibi | SSH tüneli ve sunucuda saklanan anahtar |
| SSH hesaplama hedefi | SSH hesabının sahibi | yalnız SSH; hedefte web sunucusu çalışmaz |

Birden çok kullanıcılı bir bilgisayarda `RKA_REQUIRE_TOKEN=1` verin: anahtar bu bilgisayardan gelen isteklerde de
istenir.

## Uygulanan önlemler

- **Erişim anahtarı:** `Authorization: Bearer`, çerez ya da `?token=` ile; sabit zamanlı karşılaştırma. Anahtar
  kayıtlarda `***` görünür, tarayıcı adres çubuğunda kalmaz, çözücü ve eğitim süreçlerine aktarılmaz.
- **Tarayıcı saldırılarına karşı:** anahtarsız erişim yalnız IP adresi ya da `localhost` ile (başka adlar:
  `RKA_ALLOWED_HOSTS`); başka sayfalardan gelen değiştirici istekler ve WebSocket'ler reddedilir; içerik güvenliği
  politikası ve ilgili yanıt başlıkları (gömme izni: `RKA_FRAME_ANCESTORS`); `RKA_CORS_ORIGINS` içinde `*` kabul
  edilmez. API belge sayfası dış kaynak yüklemez.
- **Girdi sınırları:** istek gövdesi ve yükleme boyutu (`RKA_MAX_UPLOAD_MB`), ağ (mesh) okuyucularında sayı ve dizin
  denetimi, Mie hesabında boyut sınırı, geometri sürecine bellek sınırı (Linux; `RKA_GEOM_MEM_GB`).
- **Dışarıdan gelen dosyalar:** model denetim noktaları yalnız veri olarak okunur (kod çalıştırmaz); başka dosyalara
  bağlanan HDF5 veri setleri, indirmeler ve uzak sonuçlar reddedilir.
- **Dosya izinleri:** yeni veri dosyaları yalnız kullanıcının kendisine açıktır (`RKA_UMASK` ile değiştirilebilir);
  `rka doctor` başkalarına açık veri klasörünü bildirir.
- **Bağımlılıklar:** konteyner ve Windows kurulumu özet (SHA-256) kilitli dosyalardan kurulur; temel imajlar özetle
  sabitlenmiştir.

## Veri akışı: bilgisayardan ne çıkar

Uygulama kullanım verisi (telemetri) göndermez ve arayüz dış adreslerden içerik yüklemez. Geometri, sonuç ve model
dosyaları `RKA_DATA_DIR` klasöründe kalır. Dışarıyla bağlantı yalnız şu durumlarda kurulur:

| Ne zaman | Nereye | Ne gider |
|---|---|---|
| Kurulum | PyPI, PyTorch dizini, paket depoları | yalnız indirme |
| Google Drive'dan veri seti (kullanıcı bağlanırsa) | Google | giriş ve seçilen dosyaların indirilmesi |
| Uzak sunucuda çalışma (masaüstü) | kullanıcının sunucusu | uygulama ve o sunucuda yüklenen tüm veriler |
| SSH hesaplama hedefine iş gönderme | hedef sunucu | iş ayarı, ağ dosyaları, gerekirse çözücü |
| Veri üretimi araçları (hazır uçak modeli istenirse) | GitHub | yalnız indirme |
| Colab not defterleri | Google Colab; istenirse herkese açık tünel | not defterine verilen tüm veriler |

Colab not defterleri deneme içindir; kurum verisiyle kullanmayın. Google Drive bağlantısı bir OAuth istemci dosyası
gerektirir (`RKA_GOOGLE_CLIENT`); belirteçler diske yazılmaz, yalnız seçilen dosyalar okunabilir.

## İşlem kaydı

`<veri klasörü>/audit/audit.jsonl`: sunucu açılışı, reddedilen erişim, anahtarın bir adresten ilk kullanımı, yükleme,
silme, dışa aktarma, iş ve eğitim başlatma ile durdurma, hedefe gönderme, model yükleme. Her satırda UTC zaman, olay,
adres, giriş biçimi, nesne kimliği ve sonuç bulunur; anahtar ve dosya içeriği yazılmaz. Dosya boyutla döner (5 MB, 5
eski dosya). **Yerel bir dosyadır, değiştirilmeye karşı korumalı değildir**; kalıcı kayıt gerekiyorsa kurumun kayıt
sistemine aktarın.

## Çevrimdışı kurulum

İnternete bağlı bir bilgisayarda imajı hazırlayın (`docker build -t rka:cpu .`), `docker save rka:cpu -o rka.tar` ile
taşıyın, hedefte `docker load -i rka.tar` ve `rka up --image rka:cpu` çalıştırın. Ağı kapalı bir ortamda bu yol henüz
sınanmadı. Windows kurulum programı seçilen parçaları (gmsh, CUDA PyTorch) kurulum sırasında indirir.

## Güncellemeler

Sürümler kendiliğinden güncellenmez. Bağımlılıklar `tools/security/lock.sh` ile yeniden kilitlenir.
`.github/workflows/security.yml` gizli bilgi taraması, bilinen açık denetimi ve yazılım bileşen listesi (SBOM,
CycloneDX) üretir; şimdilik **yalnız raporlar**, yapıyı durdurmaz. Düzeltme süreleri: [SECURITY.md](../SECURITY.md).

## Üçüncü taraf bileşenler

Python ve arayüz paketlerinin sürümlü listesi SBOM dosyalarında ve kilit dosyalarındadır (başlıcaları: FastAPI,
Uvicorn, NumPy, SciPy, h5py, Gmsh, PyTorch, PyTorch Lightning, TensorBoard, pywebview, React, three.js, Plotly).
Çözücünün C++ kitaplıkları (Eigen, HDF5, nlohmann/json, OpenMP) işletim sistemi paketlerinden gelir ve SBOM'a dahil
**değildir**. Lisanslar: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Bilinen sınırlar

- Kullanıcı hesabı ve rol yoktur: tek ortak anahtar vardır. Kayıtlar kişiyi değil adresi gösterir.
- Anahtara sahip olan, sunucu hesabının klasör adlarını ve `.h5` dosyalarını görebilir, klasör ekleyebilir ve iş
  başlatabilir. Anahtarı o hesaba erişim gibi koruyun; sunucuyu ayrı bir kullanıcıyla çalıştırın.
- Uygulama düz HTTP konuşur. Ağ üzerinden kullanımda SSH tüneli ya da önüne TLS sonlandıran bir vekil koyun.
- Diskteki veri şifrelenmez; disk şifreleme kullanın.
- Windows'ta dosya izinleri klasörün kendi erişim listesinden gelir; geometri bellek sınırı uygulanmaz.
- Masaüstü uygulaması bir sunucuya ilk bağlanışta sunucu anahtarını kaydeder (`accept-new`); sonradan değişen anahtar
  reddedilir. İlk bağlantıyı güvendiğiniz bir ağdan yapın. Kiralık sunucunun yöneticisi oradaki veriyi okuyabilir.
- Uzak sunucu kurulumu paketleri sürüm aralıklarından kurar (özet kilidi yoktur).
- PyTorch kendi dizininden sürüm numarasıyla kurulur; özeti kilitli değildir.
- Konteyner kısıtlamaları `rka up` ve `compose.yaml` ile gelir; `docker run` elle yazılırsa ya da Apptainer
  kullanılırsa aynı seçenekler kendiliğinden uygulanmaz. `rka up --no-hardening` yalnız sorun ararken kullanılmalıdır.
- Windows kurulumu, GPU ve gerçek bir uzak sunucu üzerinde bu önlemler ayrıca doğrulanmalıdır.
