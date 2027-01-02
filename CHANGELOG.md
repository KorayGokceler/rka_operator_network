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
- Açık yüzeylerde yinelemeli çözüm otomatik ayarla yakınsar: ön koşullayıcı ağ sıklığına uyar, takılırsa ikincisine
  geçilir. Kapalı cisimlerin sonuçları değişmedi.

### Geometri

- Hazır şekiller; MSH, STL, OBJ ağları; STEP ve IGES içe aktarma, onarım ve ağlama (arka planda, ilerleme ile).
- Frekansa göre ağ yeterliliği, bilinmeyen sayısı ve bellek tahmini.
- Parametrik aileler: uçak, gemi ve insansız hava aracı.

### Arayüz

- Türkçe ve İngilizce web arayüzü (Crest Studio): geometri, analiz, sonuçlar, tasarım, optimizasyon, veri seti ve model
  eğitimi sayfaları.
- Veri kaynakları: klasör ekleme, Google Drive'dan dosya seçme.
- İş kuyruğu; sunucu yeniden başlasa da süren çözümün bulunması; SSH ile başka bir makinede çözüm.
- PDF rapor: bir iş, 2-4 işin karşılaştırması ya da biten bir optimizasyon araması; Türkçe ve İngilizce, isteğe bağlı
  kurum adı ve logo. Uyarılar her zaman ilk sayfadadır.
- Yakınsamayan sonuç iş listesinde "Yakınsamadı" görünür; sonuç ekranı ne yapılacağını söyler.

### Vekil model

- Gelen dalgaya göre tam doğrusal uyarım başlığı ve akımın her bilinmeyende doğrudan tahmini; 1 milyon bilinmeyenli İHA
  eğitim ayarı (bu boyutta henüz eğitilmedi).
- Yüzey akımını tahmin eden model; uzak alan çözücüyle aynı bağıntıyla hesaplanır.
- Arayüzden eğitim: veri setine ve donanıma göre önerilen ayarlar, durdurma ve sürdürme, test tasarımlarında
  değerlendirme.
- Colab kapanınca yarıda kalan eğitim, hücre yeniden çalıştırılınca kendiliğinden sürer; hazırlıkta seçilen noktalar Drive'da
  saklanır.

### Optimizasyon

- Tasarım parametrelerinde genetik algoritma; kısıtlar; adayların çözücüyle doğrulanması.

### Kurulum

- Windows masaüstü uygulaması (kurucu), GPU sunucusuna SSH ile bağlanma.
- Konteyner imajı ve `rka` komutu (Linux, WSL2, sunucu, küme).

### Güvenlik

- Model dosyaları yalnız veri olarak okunur; içinde program parçası taşıyan `.ckpt` dosyası reddedilir (torch ≥ 2.6).
- Sunucu, tanımadığı alan adından ve başka sitelerden gelen istekleri reddeder (`RKA_ALLOWED_HOSTS` ile ad eklenir);
  istek boyutu ve bellek sınırları; kullanım kaydı (`audit/audit.jsonl`); yeni dosyalar yalnız sahibine açıktır (`RKA_UMASK`).
- Başka dosyaya bağlanan HDF5 dosyaları reddedilir. Konteyner salt okunur ve ek yetkisiz çalışır.
- Python bağımlılıkları sürüm ve özet değeriyle kilitlidir (`tools/security/lock.sh`; PyTorch yalnız sürümle).

### Sonuçların güvenilirliği

- Sonuçlarda uyarılar: yakınsamayan uyarım, seyrek ya da açık ağ. Dosyada çözücünün commit'i, derleyicisi ve ağın özeti.
- Eğitim aralığının dışındaki tahmin, açıkça istenmedikçe yapılmaz.
- Optimizasyonda çözücü sonucu modelle karşılaştırılır; istenirse daha sık ağda tekrarlanır.
- Sonuç paketi: ayarlar, tablolar, köken ve özet değerleri tek zip dosyasında.
- Çözücü bozuk ağ ve başlangıç dosyalarını açıklamayla reddeder (çıkış kodu 2).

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
| BS-07 | RWG tanımları web arayüzünden istenemez | API ya da çözücü komut satırını kullanın |
| BS-08 | Tasarım ve Optimizasyon sayfaları yalnız ürünle gelen parametrik aileleri tanır | |
| BS-09 | Optimizasyonda çözücüyle doğrulama yalnız tek yükseliş açılı veri setlerinde yapılır | |
| BS-10 | Yaklaşık 1 milyon bilinmeyenli çözüm yalnız bir kez, bir kürede ölçüldü | |
| BS-11 | Vekil modelin ağı tasarımdan tasarıma değişen ailelerdeki davranışı sınırlı sınandı | sonuçları çözücüyle doğrulayın |
| BS-12 | PyTorch yalnız sürümle kilitlidir, özet değeriyle değil; GPU sunucusuna kurulumda sürüm aralıkları kullanılır | sürüm tanımındaki paket listesini saklayın |
| BS-13 | Birbirine çok yakın açık yüzeylerde (aralık yaklaşık λ/50 ve altı) MLFMA sonucu 1 dB'yi aşan hata taşıyabilir ya da çözüm yakınsamayabilir; sonuçta uyarı çıkar. 0,5 m levha, 3 GHz örneği giderildi | yöntemi **Otomatik** bırakın (N 15 000'e kadar LU) ya da MLFMA hassasiyetini 5 basamak, en küçük kutu boyunu 0,4 λ yapıp karşılaştırın |
