# Crest Studio Kullanım Kılavuzu

| Doküman kodu | SUM (yazılım kullanıcı el kitabı) |
|---|---|
| Revizyon | A |
| Tarih | 2026-12-30 |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | Ürün geliştirme ekibi |
| Onaylayan | |

Kalın yazılan sözcükler uygulamada görünen adlardır (Türkçe arayüz). Kurulum için [KURULUM.md](KURULUM.md), kendi
veri setinizi hazırlamak için [VERI_SETI_HAZIRLAMA.md](VERI_SETI_HAZIRLAMA.md) belgesine bakın.

## 1. Ürün ne yapar, ne yapmaz

Crest Studio, mükemmel iletken (PEC) cisimlerin radar kesit alanını (RCS) hesaplar:

- Tam dalga çözücü: yüzey integral denklemini RWG temel fonksiyonlarıyla çözer (küçük problemlerde yoğun moment
  yöntemi, büyük problemlerde MLFMA).
- Vekil model: bir tasarım ailesinin çözücü sonuçlarıyla eğitilir; aynı ailedeki yeni şekiller için yüzey akımını ve
  RCS'yi saniyeler mertebesinde tahmin eder.
- Optimizasyon: tasarım parametrelerini genetik algoritmayla arar; model değerlendirir, seçilen adaylar çözücüyle
  doğrulanır.

Yapmadıkları:

- Dielektrik ya da radar soğurucu malzeme, kaplama, motor içi elektronik modellenmez: her yüzey PEC kabul edilir.
- Deniz, yer yüzeyi ya da çoklu cisim ortamı modellenmez; cisim serbest uzaydadır.
- Vekil model, eğitildiği ailenin ve frekans aralığının dışında güvenilir değildir.
- Ürün bir mühendislik analiz aracıdır. Sonuçları, bir güvenlik, belgelendirme ya da kabul kararının tek dayanağı
  yapmayın; kendi doğrulamanızı yapın. Doğruluk kanıtı ve sınırlar: [muhendislik/DOGRULAMA.md](muhendislik/DOGRULAMA.md).

## 2. Başlatma ve bağlantı

Uygulama üç biçimde kullanılır; arayüz hepsinde aynıdır.

| Biçim | Nasıl başlatılır | Erişim |
|---|---|---|
| Windows masaüstü uygulaması | Başlat menüsünden Crest Studio | Kendi penceresinde açılır; anahtar girmeniz gerekmez |
| Konteyner (Windows, Linux, sunucu, küme) | `python3 tools/rka up` | `rka up` komutunun yazdığı `http://127.0.0.1:8000/?token=...` adresi |
| GPU sunucusu (masaüstü uygulamasından) | Sağ üst menü, **Bu bilgisayar ya da GPU sunucusu…** | Uygulama SSH ile sunucuya bağlanır |

Erişim anahtarı parola yerine geçer: adresi başkasına göndermeyin. Anahtar istenmesine rağmen yoksa uygulama
"Erişim anahtarı gerekli" iletisiyle açılmaz; `?token=` ile biten tam adresi kullanın.

### 2.1 GPU sunucusuna bağlanmak (masaüstü uygulaması)

1. Sunucuyu ve SSH anahtarınızı hazırlayın ([KURULUM.md](KURULUM.md), "GPU sunucusu").
2. Sağ üstteki menüden **Bu bilgisayar ya da GPU sunucusu…** öğesini seçin.
3. **Sunucu (SSH adresi)** alanına `kullanıcı@adres` yazın (sağlayıcınızın verdiği `ssh ... -p ... -i ...` satırını
   olduğu gibi yapıştırabilirsiniz). Gerekirse **Kapı** ve **Anahtar dosyası (boş: varsayılan anahtarınız)** alanlarını
   doldurun; **Seç…** dosya penceresi açar.
4. **Bağlan**. İlk bağlantıda uygulama kendini sunucuya gönderir ve gerekli paketleri kurar; birkaç dakika sürebilir.
   **Vazgeç** ile bırakabilirsiniz.
5. Kendi bilgisayarınıza dönmek için aynı menüden **Bu bilgisayarda çalış**.

Pencere kapansa da sunucudaki uygulama ve süren eğitim çalışmaya devam eder. Sunucuyu kiralık olarak kullanıyorsanız,
işiniz bitince durdurun ([KURULUM.md](KURULUM.md)).

### 2.2 Dil, tema ve sunucu durumu

Sağ üstteki menüde **Dil** (TR | EN), **Tema** (**Açık** / **Koyu**) ve sunucu durumu (sürüm numarası, işlemci ve
bellek) bulunur. Bir sorun varsa başlıkta ayrıca **Çözücü yok** ya da **Sunucuya ulaşılamıyor** uyarısı görünür.

## 3. Ekran düzeni

Her sayfa aynı düzendedir: solda ayarlar (**Ayarları gizle** / **Ayarları göster**), ortada geometri ya da tablo,
altta grafik paneli, sağ üstte **Görünüm** menüsü. Sol bölümdeki başlıklar kapalıyken seçili değeri gösterir.

Üst menü: **Geometri**, **Analiz**, **Sonuçlar**, **Tasarım**, **Optimizasyon**, **Veri ve eğitim** (**Veri seti**,
**Model eğitimi**).

## 4. İlk örnek: küre ve Mie çözümü (yaklaşık 15 dakika)

Amaç: kurulumunuzun doğru sonuç verdiğini, analitik çözümü bilinen bir cisimle görmek.

1. **Geometri** sayfasında **Yeni şekil** bölümünü açın. **Şekil**: **Küre**. **Yarıçap** 1 (m).
2. **Ağ boyutu**: **Frekans + eleman/λ**. **Frekans** 300 MHz, **Eleman / dalga boyu** 10.
3. **Geometri oluştur**. **Ölçüler** bölümünde yüzey **Kapalı yüzey**, **Üçgen** sayısı birkaç bindir; **Ağ yeterliliği**
   bölümü **Ağ uygun** demelidir.
4. **Analiz kur**. **Frekans** 300 MHz olmalı. **Uyarım** bölümünde **Mod**: **Bistatik**. **Gelme θ (°)** 0,
   **Gelme φ (°)** 0 (**Tek değer**). **Gözlem θ (°)** 0 ile 180 arası, adım 1; **Gözlem φ (°)** 0.
5. **Polarizasyon** bölümünde **θ (düşey)** ve **φ (yatay)** ikisi de işaretli kalsın. Çözücü ayarları **Otomatik**.
6. **Analizi başlat**. İş **Sonuçlar** sayfasına düşer; aşamalar (**Matris doldurma**, **Ön koşullayıcı**, **Çözüm**,
   **Uzak alan**) canlı izlenir.
7. İş bitince **Sonuçları aç**, **RCS** sekmesi. **Referans ekle** bölümünde **Mie (PEC küre)** seçin; **Yarıçap (m)** 1.
   **Fark (sayısal − Mie)** grafiği ve her polarizasyon için **RMS fark** ile **Maks. |fark|** yazar.

Beklenen: bu kılavuz hazırlanırken alınan bir koşuda ağ 2880 üçgen, N = 4320 idi ve RMS fark θθ için 0,17 dB,
φφ için 0,07 dB çıktı; en büyük nokta farkı θθ için 1,5 dB idi (eğrinin çukurlarında). Geri saçılma (gözlem θ = 0°)
yaklaşık 5,1 dBsm, ileri saçılma (180°) yaklaşık 21,3 dBsm'dir. Süre ve bellek bilgisayara göre değişir.

## 5. Geometri

- **Yeni şekil**: **Küre**, **Kare plaka**, **Küp**, **Silindir**, **Ogive**, **Çift ogive**, **NASA badem**,
  **Koni-küre**. Ağ boyutu **Kenar uzunluğu** ya da **Frekans + eleman/λ** ile verilir.
- **Dosya yükle**: `.step`, `.stp`, `.iges`, `.igs` (CAD) ya da `.msh`, `.stl`, `.obj` (hazır üçgen ağ). CAD için
  **Hedef ağ kenarı (m)** zorunludur; CAD birimi kendiliğinden mm'den m'ye çevrilir, **Ek ölçek (CAD birimi otomatik mm→m; ×)**
  ölçek modelleri içindir. Ağ dosyalarında **Ölçek (m cinsine çarpan)** kullanılır.
- CAD dosyaları arka planda onarılır ve ağlanır; ilerleme listede görünür. Bitince **CAD raporu** bölümünde doldurulan
  delikler, **Kalan sınır kenarı** ve uyarılar yazar. Yüzey kapalı değilse CFIE kullanılamaz, EFIE seçilir; sonucu
  buna göre yorumlayın.
- **Yeniden ağ ör**: dosyayı yeniden yüklemeden yeni ağ boyutu.
- **Ağ yeterliliği**: seçilen **Frekans** için **Dalga boyu λ**, **Maks. kenar** (λ cinsinden), **Bilinmeyen sayısı N**,
  **Önerilen yöntem** ve **Tahmini bellek**.

### 5.1 Ağ seçimi

- Kural: en yüksek analiz frekansında kenar uzunluğu yaklaşık λ/10. En uzun kenar λ/8'den büyükse **Ağ çok kaba**
  uyarısı çıkar.
- Kapalı yüzeyde N ≈ 1,5 × üçgen sayısıdır. Frekans iki katına çıkarsa N yaklaşık dört katına çıkar.
- Keskin kenar ve ince ayrıntı olan cisimlerde yakınsamayı görmek için daha ince bir ağla tekrar çözün; fark sizin
  belirsizlik tahmininizdir.
- Gereğinden çok ince ağ (λ/40'tan küçük) çözümü yavaşlatır ve yinelemeli çözücünün yakınsamasını güçleştirebilir.

## 6. Analiz

Sol bölümler: **Geometri**, **Frekans**, **Uyarım**, **Polarizasyon**, **Formülasyon ve yöntem** ile
**Yinelemeli çözücü** ayarları, **Çıktılar**, **Ağ yeterliliği**. Ortada gelen dalga yönü ve polarizasyon çizilir
(**Uyarım önizlemesi**).

| Alan | Anlamı | Olağan seçim |
|---|---|---|
| **Mod** | **Monostatik**: alıcı vericiyle aynı yerde; **Bistatik**: gelme yönü sabit, gözlem yönleri taranır | amaca göre |
| **Gelme θ (°)**, **Gelme φ (°)** | dalganın geldiği yön; **Tek değer**, **Aralık** ya da **Liste** | |
| **θ (düşey)**, **φ (yatay)** | verici polarizasyonu | ikisi |
| **Formülasyon** | **Otomatik**, EFIE, MFIE, CFIE | **Otomatik** (kapalı yüzeyde CFIE, açıkta EFIE) |
| **Yöntem** | **Otomatik**, MoM, MLFMA | **Otomatik** (N 15 000'e kadar MoM) |
| **Çözücü tipi** | doğrudan (LU) ya da yinelemeli | **Otomatik** |
| **Tolerans** | yinelemeli çözücünün bağıl kalıntı hedefi | 0,001 |
| **Yüzey akımlarını kaydet** | **Hiçbiri**, **İlk uyarım**, **Tüm uyarımlar** | **İlk uyarım** |
| **Akım katsayılarını kaydet** | çözüm katsayılarını sonuç dosyasına yazar | kapalı |

Alt bölümde uyarım sayısı, N ve tahmini bellek görünür. Bir iş en çok 20 000 uyarım içerebilir. **Analizi başlat**
işi kuyruğa alır; aynı anda bir iş çalışır.

## 7. Sonuçlar (iş listesi ve sonuç görünümü)

**Sonuçlar** sayfası işleri listeler: **Ad**, **Geometri**, **Frekans**, **Durum** (**Sırada**, **Çalışıyor**,
**Tamamlandı**, **Başarısız**, **İptal edildi**), **Süre**, **İlerleme**. İş ayrıntısında aşamalar, **Anlık rezidü (mevcut
uyarım)**, **Olay günlüğü** ve **Yapılandırma** vardır. Çalışan iş **İptal et** ile durdurulur; yarım sonuç dosyası
kalmaz. Sunucu beklenmedik biçimde kapanırsa süren çözüm bir sonraki açılışta yeniden bulunur.

Tamamlanmış işin sekmeleri:

| Sekme | İçerik |
|---|---|
| **RCS** | açıya göre RCS, **Kartezyen** ya da **Kutupsal**; **CSV indir**, **PNG indir**; küre için Mie referansı |
| **Yüzey akımı** | üçgen başına akım genliği; **Doğrusal** ya da dB ölçek |
| **3B RCS deseni** | monostatik taramanın üç boyutlu gösterimi |
| **Yakınsama** | uyarım başına iterasyon sayısı ve rezidü geçmişi |

**Özet** bölümünden **HDF5 indir** ile tam sonuç dosyası alınır (biçim:
[contracts/result_hdf5.md](contracts/result_hdf5.md)).

**Rapor (PDF)** düğmesi işin raporunu yazar: ayarlar, ağ yeterliliği, grafikler, tablo, yakınsama ve sürüm bilgileri.
**Kurum adı** ve **Logo** isteğe bağlıdır ve yalnız bu tarayıcıda saklanır. **Rapor dili** arayüz dilinden farklı olabilir;
**Geometri görünsün** kapatılırsa raporda şekil ve boyut bulunmaz. Yakınsamayan uyarım, kaba ağ ve geçerlilik aralığı dışı
gibi uyarılar her zaman ilk sayfadadır. İş listesinde 2 ile 4 arasında tamamlanmış iş işaretlenirse aynı düğme onları yan
yana karşılaştıran bir rapor verir. Biten bir aramanın raporu **Optimizasyon** sayfasındadır. Rapor bir hesabın
sonucudur; ölçüm sonucu ya da uygunluk belgesi değildir.

### 7.1 Sonuçları okumak

- RCS σ_pq olarak verilir: p alıcı, q verici polarizasyonu. σθθ düşey-düşey (VV), σφφ yatay-yatay (HH) ile
  karşılaştırılabilir (z yukarı olan cisimde, yatay kesitte). Arayüzde dBsm (1 m²'ye göre dB) gösterilir.
- θ açısı +z ekseninden, φ açısı +x ekseninden +y'ye doğru ölçülür.
- Gelme açıları dalganın geldiği yönü gösterir. θ = 0° dalganın +z'den gelip −z'ye gitmesidir.
- Uçak ve gemi modellerinde burun / pruva en küçük x tarafındaysa (ürünle gelen parametrik ailelerde böyledir),
  burundan geliş φ = 180°, kuyruk tarafından geliş φ = 0°'dir. Kendi CAD modelinizde eksen yönünü **Geometri**
  sayfasındaki **Eksenler** görünümüyle denetleyin.
- Uzak alan zaman uyumu exp(+jωt)'dir. Ayrıntı: [CONVENTIONS.md](CONVENTIONS.md) (İngilizce).

## 8. Veri seti

**Veri ve eğitim** > **Veri seti**. Veri seti, bir tasarım ailesinin çözücü sonuçlarını içeren HDF5 dosyalarıdır.

**Kaynaklar** bölümü:

- **Klasör ekle**: bu bilgisayardaki ya da ağdaki bir klasörü ekler (**Bu klasörü ekle**). **Listeden çıkar** yalnızca
  listeden çıkarır; diskteki dosyalar silinmez.
- **Google Drive’dan ekle**: Google'ın kendi penceresinde dosya seçersiniz; uygulama yalnızca seçtiğiniz dosyaları
  görür ve indirir. İlk kullanımda kuruluşunuzun istemci dosyası bir kez yüklenir (**İstemci dosyasını seç**,
  [KURULUM.md](KURULUM.md)). **İndirmeyi durdur** ile durdurulan indirme, dosya yeniden seçilince kaldığı yerden sürer.

Tabloda her tasarım için **Küme** (eğitim / doğrulama / test), **Bilinmeyen (N)**, frekanslar ve parametreler görünür.
**Aç** bir tasarımı seçili frekansta sonuçlara aktarır; **Model tahmini (isteğe bağlı)** seçiliyse model tahmini de
ikinci bir iş olarak eklenir ve yan yana karşılaştırılır.

Kendi verinizi hazırlamak: [VERI_SETI_HAZIRLAMA.md](VERI_SETI_HAZIRLAMA.md).

## 9. Model eğitimi

**Veri ve eğitim** > **Model eğitimi**. Bu sayfa için PyTorch kurulu olmalıdır; ekran kartı olmadan eğitim yalnızca
küçük denemeler için uygundur.

1. **Yeni eğitim**. **Veri seti** bölümünde bir ya da birkaç dosya (ya da **Klasörün tümü**) seçin.
2. **Eğitim türü**: **Önerilen** (model boyutu ve örnekleme veri setine ve donanıma göre ayarlanır) ya da
   **Hızlı deneme** (küçük model, birkaç dakika; verinin okunduğunu ve eğitimin yürüdüğünü görmek için).
3. İsterseniz **Eğitim adı** ve **Eğitim süresi (saat)** verin. Süre verirseniz uygulama hızı ölçer ve adım sayısını
   süreye göre ayarlar. **Cihaz**: **GPU** ya da **CPU**.
4. **Gelişmiş ayarlar** altında **Eğitimde kullanılmayacak frekanslar** (modelin ara frekanslardaki başarısını ölçmek
   için) ve **Eğitim bitince test tasarımlarında değerlendir** bulunur.
5. **Eğitimi başlat**.

Eğitim arayüz kapalıyken de sürer. **Durdur** o ana kadarki modeli kaydeder; **Devam ettir** son kayıttan
sürdürür; henüz kayıt yoksa baştan başlar, hazırlanmış veriyi yeniden kullanır. Colab kapanırsa not defterindeki hücreyi
yeniden çalıştırın: yarıda kalan eğitim kendiliğinden sürer.
Eğitim ayrıntısında kayıp grafikleri, **Doğruluk (en iyi kayıt)** tablosu (**RCS hatası (dB)**, **Akım hatası, ort.**)
ve **Günlük** vardır. **Tasarımda kullan** modeli **Tasarım** sayfasında açar.

Doğruluk tablosuna bakmadan modeli kullanmayın: hata veri setinin büyüklüğüne, ailenin genişliğine ve eğitim süresine
bağlıdır. Bir model yalnızca eğitildiği aile, frekans aralığı ve açı kesiti için anlamlıdır.

## 10. Tasarım

**Tasarım** sayfası, eğitilmiş modeli olan bir parametrik ailede şekli değiştirip tahmini anında görmek içindir. Bu
sayfa ve **Optimizasyon** yalnız ürünle gelen parametrik aileleri (uçak, gemi, İHA) tanır; kendi geometrilerinizden
hazırladığınız veri setleri burada görünmez.

- **Tasarım ailesi**, **Model**; **Gelen dalga** bölümünde **Frekans**, **Polarizasyon**, **Geliş açısı φ**.
- **Şekil** bölümünde ailenin parametreleri sürgülerle değiştirilir; **Sıfırla**, **Rastgele**.
- **Çözücüyle karşılaştır**: **En yakın veri tasarımıyla karşılaştır** veri setindeki en yakın tasarımın çözücü
  sonucunu yan yana gösterir; **Eğitimde olmayan bir tasarım aç** modelin görmediği tasarımları sırayla açar.
  **Akım farkı** model ile çözücü akımının farkını gösterir.
- **Bu tasarımı referans al** şu anki RCS eğrisini gri çizgi olarak tutar. Grafikler **PNG indir** ile kaydedilir.

Sayfadaki her eğri model tahminidir, çözücü sonucu olduğu yazılmadıkça. Bazı ailelerde her tasarım yeniden
ağlanır; bunlarda hesap **Akımı hesapla** ile başlatılır, veri setindeki tasarımlar için **Çözücü sonucunu göster**
kullanılabilir.

## 11. Optimizasyon

Gerekenler: parametrik bir veri seti ve onunla eğitilmiş bir model; doğrulama için çözücü.

1. **Tasarım ailesi** ve **Model** seçin; **Başlangıç tasarımını düzenle** ile başlangıcı ayarlayın (ya da **Tasarım**
   sayfasında **Bu tasarımı optimize et**).
2. **Hedef**: **En küçük**, **En büyük** ya da **Hedef değer** (**Hedef RCS (dBsm)**). **Seçilen açılar üzerinden**:
   **ortalama**, **%90 değeri** ya da **tepe**.
3. **Geliş açısı φ: başlangıç, bitiş, adım (°)**, **Frekanslar**, **Polarizasyonlar**. Açı yönü için Bölüm 7.1'e bakın
   (ürünle gelen ailelerde burundan geliş 180°'dir).
4. **Değişkenler**: hangi parametreler hangi sınırlar içinde değişecek.
5. **Kısıtlar**: **İç hacmi koru**; **Eğitim tasarımlarına yakın kal** (açık bırakmanız önerilir: eğitim tasarımlarına uzak
   şekillerde tahmin güvenilmez olur).
6. **Arama**: **Nesil büyüklüğü**, **Nesil sayısı**. **Aramayı başlat**. En iyi değer 8 nesil boyunca iyileşmezse arama
   kendiliğinden biter; **Aramayı durdur** ile bulunanlar korunur.
7. En iyi adayları işaretleyip **Çözücüyle doğrula**. Tabloda **Model tahmini (dBsm)** ve **Çözücü (dBsm)** yan yana yazar;
   **CSV indir** ile alınır.

Yalnızca çözücüyle doğrulanan değerler sonuçtur. Genetik algoritma en iyi tasarımın bulunduğunu kanıtlamaz. Aynı anda
bir arama çalışır; uygulama kapanırsa arama durur, bulunanlar kalır. Doğrulama şu an tek yükseliş açılı veri
setlerinde yapılabilir.

## 12. İletiler ve çözümleri

| İleti | Ne yapmalı |
|---|---|
| "Erişim anahtarı gerekli" | `rka up` komutunun yazdığı tam adresi kullanın (`?token=...`) |
| **Sunucuya ulaşılamıyor** | uygulamanın çalıştığını denetleyin (`rka status`); SSH tünelini yeniden kurun |
| **Çözücü yok** | kurulum eksik; [KURULUM.md](KURULUM.md). İşler başlatılamaz |
| "Geometri hâlâ işleniyor; hazır olunca tekrar deneyin" | geometri listesindeki ilerlemeyi bekleyin |
| "Geometri işlenemedi, ağ yok: …" | **CAD raporu** ve iletideki nedene bakın; CAD dosyasını düzeltin ya da hedef kenarı değiştirin |
| "STEP/IGES için metre cinsinden pozitif bir hedef kenar uzunluğu girin" | **Hedef ağ kenarı (m)** alanını doldurun |
| "Yüzey kapalı değil … CFIE kullanılamaz, EFIE seçilecek" | sonuç EFIE ile hesaplanır; mümkünse CAD'i kapalı hale getirin |
| İş **Başarısız**, iletide bellek | ağı kabalaştırın ya da **Yöntem** olarak MLFMA seçin |
| İş listesinde **Yakınsamadı**, sonuç üstünde **Sonuç güvenilir değil** | uyarıdaki **Ne yapmalı?** cümlesini uygulayıp yeniden çözün; o açılardaki değerleri kullanmayın. Ayarlar **Otomatik** ise önce **Yakınsama** sekmesine bakın |
| "Zaten çalışan bir eğitim var" | önce süren eğitimi **Durdur** |
| "GPU bulunamadı: cihaz olarak CPU seçin" | **Cihaz**: **CPU**, ya da NVIDIA sürücüsünü denetleyin |
| "Google Drive bağlantısı bu kurulumda henüz açılmadı" | istemci dosyasını yükleyin ([KURULUM.md](KURULUM.md)) |
| "Diskte yer yok: …" | yer açın; indirme kaldığı yerden sürer |
| "Sunucu anahtarı kabul etmedi" | SSH kullanıcı adını ve anahtar dosyasını denetleyin |
| "Sunucuda yer az: …" | sunucuda en az 12 GB boş yer gerekir |

Günlük dosyaları: masaüstü uygulaması `%LOCALAPPDATA%\Crest Studio\logs\crest-studio.log`; konteyner `docker logs rka`;
her işin kendi günlüğü iş sayfasında **Olay günlüğü** ve veri klasöründe `jobs/<iş>/solver.log`.

## 13. Sınırlar

| Konu | Sınır |
|---|---|
| Malzeme | yalnız PEC |
| Ağ | RWG üçgen ağ; frekansa uygunluğu kullanıcı sorumluluğundadır |
| Problem büyüklüğü | 1 004 670 bilinmeyenli PEC küre 4 çekirdek ve 15 GB bellekli bir makinede tek bir koşuda çözüldü ([muhendislik/DOGRULAMA.md](muhendislik/DOGRULAMA.md)); daha büyük problemler denenmedi |
| Dosya yükleme | varsayılan en çok 500 MB |
| Uyarım | iş başına en çok 20 000 |
| Model tahmini | yalnız eğitildiği aile, frekans aralığı ve açı kesiti |
| Kullanıcı | tek kullanıcılı kullanım için tasarlanmıştır; erişim anahtarı tektir |

Denenmemiş kurulum yolları: [KURULUM.md](KURULUM.md), "Ne denendi, ne denenmedi".

## 14. Yedekleme ve kaldırma

Bütün geometriler, işler, sonuçlar, veri setleri ve modeller veri klasöründedir; yedek, bu klasörün kopyasıdır.

| Kurulum | Veri klasörü | Kaldırma |
|---|---|---|
| Windows uygulaması | `%LOCALAPPDATA%\Crest Studio` | Windows Ayarlar, Uygulamalar, Crest Studio; veri klasörü kalır, istemiyorsanız elle silin |
| Konteyner | `rka up --data` ile verdiğiniz klasör | `rka down`, sonra imajı ve klasörü silin |
| GPU sunucusu | sunucuda `crest-studio` klasörü | [KURULUM.md](KURULUM.md), "GPU sunucusu" |

## 15. Sözlük

| Terim | Açıklama |
|---|---|
| RCS, σ | radar kesit alanı; birimi m², gösterimi dBsm |
| PEC | mükemmel elektrik iletkeni |
| RWG | üçgen ağın kenarlarında tanımlı akım temel fonksiyonu |
| N | bilinmeyen sayısı (iç kenar sayısı) |
| MoM | moment yöntemi (yoğun matris) |
| MLFMA | çok seviyeli hızlı çok kutuplu yöntem |
| EFIE, MFIE, CFIE | elektrik, manyetik ve birleşik alan integral denklemleri |
| Monostatik / bistatik | alıcı vericiyle aynı / farklı yönde |
| Vekil model | çözücü sonuçlarından eğitilen tahmin modeli |
| Uyarım | bir gelme yönü ve bir polarizasyon |
