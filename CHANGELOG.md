# Değişiklik günlüğü

Bu dosya [Keep a Changelog](https://keepachangelog.com/tr-TR/1.1.0/) düzenini izler. Sürüm numarası `VERSION`
dosyasındadır ve bütün bileşenler aynı numarayı taşır. Veri dosyalarının biçim numaraları (`format_version`) ayrıdır.

Her yeni sürümde bu dosyaya bir bölüm eklenir; sürüm etiketi (`vX.Y.Z`) yalnız testler o commit üzerinde geçtikten
sonra konur.

## [0.2.0] - yayımlanmadı

İlk numaralı sürüm: o güne kadarki geliştirmenin özeti. Daha önce etiketlenmiş bir sürüm yoktur.

### Çözücü

- PEC cisimler için EFIE, MFIE ve CFIE; yoğun moment yöntemi ve MLFMA; doğrudan ve yinelemeli çözüm.
- Aynı ağda çok sayıda uyarımın blok halinde çözülmesi.
- İlerleme olayları, iptal (yarım sonuç dosyası bırakmadan), anlamlı çıkış kodları.
- HDF5 sonuç dosyası; istenince yüzey akımları, RWG tanımları ve katsayıları.

### Geometri

- Hazır şekiller; MSH, STL, OBJ ağları; STEP ve IGES içe aktarma, onarım ve ağlama (arka planda, ilerleme ile).
- Frekansa göre ağ yeterliliği, bilinmeyen sayısı ve bellek tahmini.
- Parametrik aileler: uçak, gemi ve insansız hava aracı.

### Arayüz

- Türkçe ve İngilizce web arayüzü (Crest Studio): geometri, analiz, sonuçlar, tasarım, optimizasyon, veri seti ve model
  eğitimi sayfaları.
- Veri kaynakları: klasör ekleme, Google Drive'dan dosya seçme.
- İş kuyruğu; sunucu yeniden başlasa da süren çözümün bulunması; SSH ile başka bir makinede çözüm.

### Vekil model

- Yüzey akımını tahmin eden model; uzak alan çözücüyle aynı bağıntıyla hesaplanır.
- Arayüzden eğitim: veri setine ve donanıma göre önerilen ayarlar, durdurma ve sürdürme, test tasarımlarında
  değerlendirme.

### Optimizasyon

- Tasarım parametrelerinde genetik algoritma; kısıtlar; adayların çözücüyle doğrulanması.

### Kurulum

- Windows masaüstü uygulaması (kurucu), GPU sunucusuna SSH ile bağlanma.
- Konteyner imajı ve `rka` komutu (Linux, WSL2, sunucu, küme).

### Belgeler ve sürüm yönetimi

- Tek sürüm numarası; testleri grup grup çalıştıran `tools/run_tests.py` ve sürekli tümleştirme tanımı.
- Kullanım kılavuzu, veri seti hazırlama kılavuzu, gereksinimler ve izlenebilirlik, test planı ve raporu, sürüm tanımı.
- Yazılım tasarım tanımı, arayüz dizini ve `openapi.json`, doğrulama ve geçerlilik sınırları belgesi, kalite ve
  yapılandırma planları.

### Bilinen sorunlar

| Kimlik | Sorun | Geçici çözüm / durum |
|---|---|---|
| BS-01 | Windows masaüstü uygulaması gerçek bir Windows bilgisayarında denenmedi | ilk kurulumu tedarikçiyle birlikte yapın |
| BS-02 | NVIDIA kartıyla eğitim ve tahmin gerçek donanımda denenmedi | işlemciyle çalışır |
| BS-03 | Kiralık GPU sunucusuna bağlanma ve gerçek küme denenmedi | |
| BS-04 | SSH ile uzak çözüm (tanımlı hedef) yalnız taklit bir `ssh` programıyla denendi | |
| BS-05 | Google Drive bağlantısı gerçek bir Google hesabıyla denenmedi; Docker konteynerinde kurulamaz | dosyaları indirip klasör ekleyin |
| BS-06 | `.hdf5` uzantılı veri seti dosyaları listede görünmez | uzantıyı `.h5` yapın |
| BS-07 | RWG tanımları web arayüzünden istenemez | API ya da çözücü komut satırını kullanın |
| BS-08 | Tasarım ve Optimizasyon sayfaları yalnız ürünle gelen parametrik aileleri tanır | |
| BS-09 | Optimizasyonda çözücüyle doğrulama yalnız tek yükseliş açılı veri setlerinde yapılır | |
| BS-10 | Yaklaşık 1 milyon bilinmeyenli çözüm yalnız bir kez, bir kürede ölçüldü | |
| BS-11 | Vekil modelin ağı tasarımdan tasarıma değişen ailelerdeki davranışı sınırlı sınandı | sonuçları çözücüyle doğrulayın |
| BS-12 | Bağımlılık sürümleri tam kilitli değil; aynı kaynaktan iki kurulum farklı paket sürümleri alabilir | sürüm tanımındaki paket listesini saklayın |
| BS-13 | Açık yüzeylerde (EFIE) yinelemeli çözücü yakınsamayabilir (0,5 m levha, 3 GHz örneğinde gözlendi) | küçük problemlerde çözücü olarak **Doğrudan (LU)** seçin |
