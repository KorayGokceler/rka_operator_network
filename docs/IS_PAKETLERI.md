# İş paketleri ve yol haritası

> **İç belge, müşteriye verilmez.** Başlangıç: 1 Ocak 2027, sürüm 0.2.0. Öneridir; sıra ve kapsam ürün sahibinin
> kararıyla değişir. Ürünün bugünkü davranışı için [KULLANIM_KILAVUZU.md](KULLANIM_KILAVUZU.md) geçerlidir.

## 1. Hedef: "kullanılabilir" ne demek?

Bir mühendis, geliştiriciden yardım almadan şu zinciri baştan sona yürütebilmelidir:

**CAD dosyası → ağ → çözüm → veri seti → model eğitimi → optimizasyon → çözücüyle doğrulama → rapor**

Her adımda sonuca ne kadar güvenebileceğini de görmelidir.

### Sürümler

| Sürüm | Adı | Kim kullanır | Ne zaman çıkar |
|---|---|---|---|
| 0.3 | Gösterim | biz, kendi bilgisayarımızda | zincir gerçek Windows bilgisayarında aksamadan çalışınca |
| 1.0 | Tek mühendis | pilot müşteride bir kişi | bölüm 1'deki zincir yardımsız tamamlanınca |
| 1.5 | Ekip | müşteri ekibi, kapalı ağ | ortak sunucu, kullanıcı hesapları, bakım süreci hazır olunca |
| 2.0 | Geniş fizik | farklı problem sınıfları | malzeme ve on milyonlarca bilinmeyen doğrulanınca |
| 3.0 | Tam ölçek | araştırma | uçak boyunda cisim, X bandı |

### Tabloların okunuşu

- **Boy:** K = tek oturumluk iş, O = birkaç oturum, B = çok oturum ya da büyük hesap gerektirir.
- **Kim:** C = Claude tek başına yapar, S = ürün sahibi yapar, C+S = sahibin makinesi, hesabı ya da kararı gerekir.
- **Önce:** başlamadan bitmesi gereken paket.

## 2. Bugün ne var?

| Alan | Durum |
|---|---|
| Çözücü | PEC; EFIE, MFIE, CFIE; MoM ve MLFMA; yalnız işlemci, tek makine. 1 004 670 bilinmeyenli küre bir kez çözüldü |
| Geometri | STL, OBJ, MSH, STEP, IGES; onarım, ağlama; parametrik uçak, gemi, İHA aileleri |
| Vekil model | Eğitim ve tahmin arayüzde. Kendi mimarimiz (`arch: rcs`) var, büyük veride eğitilmedi. 1 milyonluk İHA ayarı hazır (`uav_1m_linear.yaml`); tanıtım modeli (`arch: abupt`) satılamaz |
| Optimizasyon | Tek hedefli genetik algoritma; açı, frekans ve polarizasyon üzerinden istatistik; farklı adayları çözücüyle doğrulama |
| Veri | 34 parametreli İHA seti (256 tasarım, yaklaşık 1 milyon bilinmeyen, yalnız 9,65 GHz); PRIME seti (10-15 GHz) |
| Kurulum | Windows kurucusu sanal makinede sınandı; gerçek bilgisayar, kiralık GPU ve küme denenmedi |
| Belgeler | Gereksinim, tasarım, test ve kalite belgeleri taslak; onay ve bağımsız inceleme yok |

## 3. İş paketleri

### A. Vekil model

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| A1 | **Doğrusal uyarım başlığı.** Katsayıları geometri ve frekans üretir; gelen alan yalnız bunlarla çarpılır ve yüzeyde yayılır. PO başlangıcı ve faz çıkarma kalır | Toplama ve ölçekleme testi sayısal hata düzeyinde; küçük veride eski başlıkla aynı bütçede karşılaştırma tablosu | - | O | C | 1.0 |
| A2 | **Gövde seçimi.** `galerkin`, `transolver` ve `anchor` aynı parametre ve süreyle; `anchor` seçeneğinin lisans durumu ayrıca incelenir | En az 3 tohumla tablo; yalnız lisansı uygun gövdeler aday | A1 | O | C | 1.0 |
| A3 | **1 milyon bilinmeyen için ayar.** Token sayısı yüzey alanı/λ² ile artar; bellek ve adım süresi ölçülür | GPU'da kısa deneme: bellek sınırı içinde, kayıp düşüyor, tam eğitimin süresi ve ücreti hesaplanmış | A2, F2 | O | C+S | 1.0 |
| A4 | **İlk satılabilir model.** İHA setinde tam eğitim | 32 test tasarımında doğruluk kartı; bölüm 5 kararı | A3, D1, D2 | B | C+S | 1.0 |
| A5 | **İsteğe bağlı polarizasyon.** 45° ve dairesel sonuçlar θ ve φ çözümlerinin karmaşık toplamından | Çözücü sonucuyla aynı | - | K | C | 1.0 |
| A6 | **Frekans genellemesi.** Frekans adımı cismin boyuna göre seçilir; ara frekansta hata ölçülür | Görülmemiş frekansta hata, iki komşunun ortalamasından belirgin düşük | A4, D4 | B | C+S | 1.5 |
| A7 | **Aileler arası genelleme.** Birden çok ailede ön eğitim, yeni ailede az tasarımla ince ayar | Yeni ailede, sıfırdan eğitime göre kaç tasarım kazandırdığı ölçülmüş | A4, D5 | B | C+S | 2.0 |
| A8 | **Türevli tahmin.** Parametreye göre RCS türevi | Sonlu farkla uyumlu | A4 | O | C | 2.0 |

### B. Tahmine güven

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| B1 | **RCS düzeltmesi.** Tahmin edilen akım denkleme bir kez konur, kalan hatayla RCS düzeltilir | Küçük örnekte kazanç ve ek süre tablosu. Kazanç yoksa iş kapatılır | - | O | C | 1.0 |
| B2 | **Karşılıklılık göstergesi.** A'dan B'ye ve B'den A'ya saçılmanın farkı | Farkın gerçek hatayla ilişkisi ölçülmüş. İlişki zayıfsa arayüze konmaz | - | K | C | 1.0 |
| B3 | **Güven aralığı.** `arsiv` dalındaki çalışma ana koda alınır | %90 aralık, test tasarımlarının yaklaşık %90'ını kapsıyor | A4 | O | C | 1.0 |
| B4 | **Modelden çözücüye geçiş.** Aralık genişse uygulama çözücüyle hesaplamayı önerir; modelin akımı başlangıç tahmini olur | Tek tıkla geçiş; yineleme sayısındaki kazanç ölçülmüş | B3 | O | C | 1.5 |
| B5 | **Etkin öğrenme.** Hangi tasarımların çözülmesinin modele en çok katkı vereceği seçilir | Aynı hata için rastgele seçime göre daha az çözüm | B3 | B | C+S | 1.5 |

### C. Tasarım ve optimizasyon

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| C1 | **Gerçek kazanç raporu.** Modelin önerdiği iyileşme ile çözücünün gördüğü yan yana | En az 10 farklı aday; tahmin edilen iyileşmenin ne kadarının gerçek olduğu yazılı | A4 | O | C+S | 1.0 |
| C2 | **Güvene göre arama.** Hedefe belirsizlik payı eklenir; model hatasını sömüren adaylar elenir | C1 raporunda doğrulanan aday oranı artmış | B3, C1 | O | C | 1.0 |
| C3 | **Kullanıcının kendi ailesi.** Tasarım ve Optimizasyon sayfaları ürünle gelen ailelerle sınırlı kalmaz (BS-08) | Parametre tablosu ve ağları verilen yabancı bir aileyle baştan sona deneme | D3 | B | C | 1.0 |
| C4 | **Birden çok yükseliş açısı** (BS-09) | Çözücü doğrulaması her yükseliş açısında çalışıyor | - | O | C | 1.0 |
| C5 | **Çok hedefli arama.** Pareto eğrisi: RCS ile hacim, ağırlık ya da sürükleme | Bilinen test fonksiyonlarında doğru eğri; arayüzde seçim | C2 | O | C | 1.5 |
| C6 | **Aerodinamik bağlantısı.** Önce hızlı girdap kafes yöntemi, sonra dış çözücüyle doğrulama | 10-15 tasarımda sıralama uyumu en az 0,9 | C5 | B | C | 2.0 |
| C7 | **Aramada kendini yenileme.** En iyi adaylar çözülür, model güncellenir, arama sürer | Aynı hesap bütçesinde tek seferlik aramadan daha iyi doğrulanmış tasarım | B5, C2 | B | C+S | 2.0 |
| C8 | **Türev tabanlı ince arama** | Genetik algoritmanın sonucunu daha az hesapla iyileştiriyor | A8 | O | C | 2.0 |

### D. Veri

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| D1 | **Eldeki seti denetleme.** İHA dosyasının tamlığı, bozuk etiketler, akımın birkaç üçgende yığıldığı örnekler | Denetim raporu; şüpheli tasarımlar işaretli | - | K | C+S | 1.0 |
| D2 | **Test tasarımları.** 32 test tasarımının TRUBA'da çözülmesi | Dosya toplanmış, eğitim verisiyle çakışma yok | - | K | S | 1.0 |
| D3 | **Veri seti sihirbazı.** Kullanıcı kendi geometri klasörünü ve parametre tablosunu seçer; uygulama denetler, çözer, paketler | Ürünle gelmeyen geometrilerle deneme tamam | - | B | C | 1.0 |
| D4 | **Çok frekanslı set.** Frekans adımı ve açı sayısı hesapla seçilir | Küçük örnekte yeterlilik gösterilmiş; tam setin maliyeti onaylanmış | A4 | B | C+S | 1.5 |
| D5 | **İkinci ve üçüncü aile** | Her aile için denetim raporu | D3 | B | C+S | 2.0 |
| D6 | **Veri sicili.** Her dosyanın kaynağı, hakları, çözücü sürümü ve özeti | Modelin hangi veriyle eğitildiği model kartından bulunuyor | - | O | C | 1.5 |

### E. Çözücü

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| E1 | **Açık yüzeyde yakınsama** (BS-13) | 0,5 m levha, 3 GHz örneği yinelemeli çözücüyle yakınsıyor ya da otomatik olarak doğrudan çözücü seçiliyor | - | O | C | 1.0 |
| E2 | **1 milyon bilinmeyen kaydı** (BS-10) | Küre ve İHA'da yinelenmiş koşu; süre, bellek ve hata yazılı | - | O | C+S | 1.0 |
| E3 | **Önkoşullandırıcı.** Zor geometride yineleme sayısını düşürme | Seçilen 5 zor örnekte toplam süre azalmış | E2 | B | C | 1.5 |
| E4 | **GPU'da MLFMA.** Önce en pahalı adım, sonra tamamı | Aynı hatada işlemciye göre hız ölçülmüş | E2, F2 | B | C+S | 2.0 |
| E5 | **Çok makineye dağıtma** | 10 milyon bilinmeyen doğrulanmış; verim eğrisi | E3 | B | C+S | 2.0 |
| E6 | **Malzeme.** Önce yüzey empedansı, sonra homojen dielektrik | Kaplı ve dielektrik kürede Mie serisiyle uyum | - | B | C | 2.0 |
| E7 | **Ek çıktılar.** Yakın alan, genişbant menzil profili | Analitik örneklerle uyum | - | O | C | 1.5 |
| E8 | **Uyarlamalı ağ.** Hatanın büyük olduğu yerde ağ sıklaşır | Aynı doğruluğa daha az bilinmeyenle ulaşma | E2 | B | C | 2.0 |
| E9 | **Tam ölçek.** 200 m² yüzey, 10 GHz, λ/10: yaklaşık 77 milyon bilinmeyen | Önce 10, sonra 30 milyonla süre ve bellek eğrisi; gidilip gidilmeyeceği kararı | E4, E5 | B | C+S | 3.0 |

E9'daki sayı hesapla bulundu (kenarı 3 mm eşkenar üçgen). 1 milyonda ölçülen 7,2 GB doğrusal büyürse yaklaşık 550 GB
bellek eder; bu bir öngörüdür, yineleme sayısının artışını içermez.

### F. Hesap altyapısı

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| F1 | **SSH ile uzakta eğitim.** Başlat, izle, durdur, modeli geri al | Yerel SSH sunucusunda baştan sona test | - | B | C | 1.0 |
| F2 | **Gerçek GPU denemesi** (BS-02, BS-03) | Kiralık GPU'da kurulum, tahmin ve kısa eğitim; yazılı adımlar | - | O | C+S | 1.0 |
| F3 | **Büyük dosya taşıma.** Kaldığı yerden sürme, özet denetimi, önbellek temizliği | 40 GB dosyada kesinti denemesi | F1 | O | C+S | 1.0 |
| F4 | **Maliyet göstergesi.** İş başlamadan süre, bellek ve ücret tahmini | Ölçülen değerle farkı kayıtlı | F2 | K | C | 1.5 |
| F5 | **Küme (Slurm) desteği** uygulamanın içinden | Gerçek kümede bir çözüm ve bir eğitim | F1 | B | C+S | 1.5 |
| F6 | **Ortak sunucu.** Birden çok kullanıcının sırası ve kotası | İki kullanıcıyla eşzamanlı deneme | G5 | B | C | 1.5 |

### G. Uygulama ve kullanım

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| G1 | **Baştan sona yol gösterme.** Sıradaki adımı gösteren proje ekranı | Ürünü bilmeyen biri kılavuzsuz ilk sonucunu alıyor | - | O | C | 1.0 |
| G2 | **Hazır örnek proje.** Küçük geometri, veri ve model; internetsiz açılır | Kurulumdan sonra 10 dakika içinde anlamlı sonuç | A4 | O | C | 1.0 |
| G3 | **Otomatik rapor.** Ayarlar, şekiller, doğruluk ve uyarılarla PDF | Aynı iş iki kez aynı raporu veriyor | - | O | C | 1.0 |
| G4 | **Kullanıcı denemesi.** Ekip dışından 2-3 mühendis | Takılınan yerlerin listesi, önemlileri giderilmiş | G1, I1 | O | S | 1.0 |
| G5 | **Kullanıcı hesapları ve yetki** | Roller, oturum kaydı, kapalı ağda çalışma | - | B | C | 1.5 |
| G6 | **Proje paylaşma ve karşılaştırma.** Tasarım sürümleri, fark görünümü | İki sürüm yan yana | G5 | O | C | 1.5 |
| G7 | **Betik arayüzü.** Python kütüphanesi ve örnekler | Arayüzdeki her ana iş betikle yapılabiliyor | - | O | C | 1.5 |
| G8 | **CAD bağlantısı.** Parametrik CAD'den otomatik geometri | Bir CAD programıyla gidiş dönüş | C3, G7 | B | C+S | 2.0 |

### H. Doğrulama ve geçerleme

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| H1 | **Yayımlanmış ölçümler.** Ogive, badem, çift ogive, koni-küre | Kaynağı ve hakları belli referans veri; her cisim için hata tablosu | - | O | C+S | 1.0 |
| H2 | **Model doğruluk raporu** (ML-07) | Sürümü ve verisi belli, başkasının yineleyebileceği rapor | A4 | O | C | 1.0 |
| H3 | **Ağ yakınsaması.** Eğitim etiketlerinin kendi hatası | Her frekans için hata payı | E2 | O | C+S | 1.0 |
| H4 | **Ticari çözücüyle karşılaştırma** | En az 5 cisim; yazılımın lisans koşulları yayına izin veriyorsa raporlanır | H1 | O | S | 1.5 |
| H5 | **Bağımsız doğrulama.** Üniversite ya da müşteri | İmzalı rapor | H1, H2 | B | S | 1.5 |
| H6 | **Kendi ölçümümüz.** Yankısız odada basit bir cisim | Ölçüm belirsizliğiyle birlikte karşılaştırma | H5 | B | S | 2.0 |

### I. Kurulum, lisans, güvenlik, kalite

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| I1 | **Gerçek Windows denemesi** (BS-01) | Temiz bilgisayarda kurulum, çözüm, kaldırma; bulunan hatalar giderilmiş | - | K | S, sonra C | 0.3 |
| I2 | **Ağlayıcı lisansı.** Kurucu gmsh'yi içermez, kullanıcı isterse indirir; kod onu doğrudan çağırdığı için hukuki durum yine de açık | Ticari lisans, ayrı program ya da başka ağlayıcı kararı uygulanmış | - | O | C+S | 1.0 |
| I3 | **Ürün lisansı ve sözleşmesi** | LICENSE dosyası ve son kullanıcı sözleşmesi | I2 | K | S | 1.0 |
| I4 | **İmzalı kurulum ve güncelleme** | İmzalı kurucu; eski sürümden veri kaybetmeden geçiş | I1 | O | C+S | 1.0 |
| I5 | **Kapalı ağ kurulumu** | İnternetsiz bilgisayarda tek paketle kurulum | I2, I4 | O | C+S | 1.5 |
| I6 | **Lisans anahtarı.** Süre ve özellik sınırı, internetsiz | Süresi bitince veri okunur kalır, yeni iş başlamaz | I3 | O | C | 1.5 |
| I7 | **Sızma testi** | Dış rapor; önemli bulgular giderilmiş | G5 | O | S, sonra C | 1.5 |
| I8 | **Kalite kayıtları.** Belgelerdeki roller, onaylar, inceleme ve hata göstergeleri | Her sürümde doldurulmuş kayıt; ikinci bir insanın incelemesi | - | O | C+S | 1.5 |

### J. Müşteri ve iş

| No | İş | Bitti ölçütü | Önce | Boy | Kim | Sürüm |
|---|---|---|---|---|---|---|
| J1 | **Gösterim akışı.** 10 dakikalık canlı akış ve internetsiz yedek | İki kez arka arkaya aksamadan provası yapılmış | I1 | K | C+S | 0.3 |
| J2 | **Veri hakkı.** TRUBA'da üretilen verinin ticari kullanımı | Yazılı yanıt | - | K | S | 1.0 |
| J3 | **Pilot tanımı.** Tek problem, kabul ölçütü, teslimler, ücret | Müşteriyle yazılı anlaşma | J1 | O | S | 1.0 |
| J4 | **Destek başvurusu.** Şirket kurulmadan önce koşulları kontrol edilir | Başvuru ya da gerekçeli vazgeçme | - | O | S | 1.0 |
| J5 | **Hukuk.** Kod hakları, ihracat denetimi, gizlilik | Avukat görüşü | J3 | O | S | 1.0 |
| J6 | **Destek ve bakım.** Hata bildirme, yanıt süresi, sürüm takvimi, eğitim içeriği | Pilot müşteriyle denenmiş | J3 | O | C+S | 1.5 |

## 4. Sıra

Her satır bir öncekinden sonra başlar; aynı satırdakiler sırayla ama birbirini beklemeden yapılabilir.

| Aşama | Claude | Ürün sahibi | Sonunda elimizde |
|---|---|---|---|
| 1. Gösterim | J1 | I1, J2, D2 | 0.3: Windows'ta çalışan gösterim |
| 2. Model temeli | A1, A2, B1, B2, A5, D1 | J4, Hugging Face dosya kontrolü | hangi mimarinin eğitileceği belli |
| 3. GPU ve ilk model | F1, A3, A4, F3 | F2, harcama onayı | satılabilir ilk model ve doğruluk kartı |
| 4. Güven ve arama | B3, C1, C2, C4, H2 | sonuçların yorumu | çözücüyle doğrulanmış tasarım |
| 5. Herkesin verisi | D3, C3, G1, G2, G3 | G4 | yardımsız kullanılan zincir |
| 6. Sürüm 1.0 | E1, E2, H1, H3, I2, I4 | I3, J3, J5 | 1.0 ve pilot |
| 7. Ekip sürümü | B4, B5, C5, E3, E7, F4-F6, G5-G7, I5, I6, A6, D4, D6 | H4, H5, I7, I8, J6 | 1.5 |
| 8. Geniş fizik | E4-E6, E8, A7, A8, C6-C8, D5, G8 | H6 | 2.0 |
| 9. Tam ölçek | E9 | yatırım kararı | 3.0 |

**Öne alınabilir:** pilot müşteri malzeme isterse E6, kapalı ağ isterse I5 aşama 6'ya gelir. 1.5 ve sonrası, pilotta
öğrenilenlere göre yeniden sıralanır; bugünkü sırası kesin değildir.

## 5. Karar noktaları

| Ne zaman | Soru | Evet | Hayır |
|---|---|---|---|
| A2 sonu | Yeni başlık küçük veride eskisini geçti mi? | A3 | eski başlıkla sürdür, büyük eğitime yeni bir gerekçe bul |
| A3 sonu | Eğitim ücreti ve süresi kabul edilebilir mi? | A4 | modeli küçült ya da örneği azalt |
| A4 sonu | Model tasarımları doğru sıraya koyuyor mu? Sınır değer eğitimden **önce** yazılır | C1 | B5 ile veri ekle ya da A1'e dön |
| C1 sonu | İyileşmenin çoğu çözücüde de görülüyor mu? | C2, sonra 1.0 | aramayı eğitim bölgesine daralt, C7'yi öne al |
| 1.0 sonu | Ödeme yapan pilot var mı? | 1.5 | özellik eklemeyi durdur, müşteri görüşmelerine dön |
| E5 sonu | 10 milyonda süre ve bellek öngörüye uyuyor mu? | E9 | tam ölçek yerine melez yöntemleri araştır |

## 6. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| TRUBA verisi ticari üründe kullanılamaz | İlk model satılamaz | J2 hemen; gerekirse veri ücretli yeniden üretilir |
| Tasarım başına 20 açı yetmez | Model zayıf kalır | A1 (doğrusal yapı), B5 |
| Model yalnız 9,65 GHz'de geçerli | Müşteri başka frekans ister | Açıkça yazılır; A6, D4 |
| Genetik algoritma model hatasını sömürür | Sahte iyileşme | C1, C2; çözücü doğrulaması zorunlu |
| Tek kişi her şeyi yapıyor | İş durur, bağımsız inceleme olmaz | Küçük paketler, yazılı kararlar, I8 |
| Özellik çoğalır, kullanan olmaz | Zaman kaybı | 1.0 sonundaki karar noktası |

## 7. Çalışma biçimi

1. Her paketin ajana gönderilecek hazır mesajı [AJAN_GOREVLERI.md](AJAN_GOREVLERI.md) içindedir. Yeni oturumda
   "`docs/AJAN_GOREVLERI.md` içindeki A1 görevini yap" demek yeterlidir. Aynı grupta aynı anda tek paket yürür.
2. Paket; kod, test, belge ve kısa sonuç özetiyle biter. Ölçütü tutmayan paket "bitti" yazılmaz, nedeni yazılır.
3. Sahibine yalnız para, silme, dışarıya ileti ve ürün yönü sorulur.
4. Biten paket aşağıya tarih, sonuç ve commit ile eklenir.

**Sahibin kararı (1 Ocak 2027):** İHA eğitimi çapa dikkati, her adımda rastgele seçilen sorgu noktaları, bütün
bilinmeyenlerde doğrudan tahmin ve doğrusal başlıkla yapılacak. Ayar `surrogate/configs/sweeps/uav_1m_linear.yaml`.
Bu yüzden A2'de gövde `anchor` ile başlanır, kodunun lisans incelemesi satıştan önce yine yapılır; A3'te bu ayarın belleği
ve adım süresi GPU'da ölçülür. L4'te ilk ölçüm (12 blok, 32.768 sorgu, kayıpta RCS var): 8 akımla 20,4 GB, 4 akımla 13,3 GB ve adım
6,1 s. Bunun üzerine eğitimden bütün yüzeyi isteyen RCS kaybı çıkarıldı, gövde 6 bloğa ve sorgu 16.384'e indirildi.

| Paket | Tarih | Sonuç | Commit |
|---|---|---|---|
| A1 | 1 Ocak 2027 | Ölçütler tuttu. Test tasarımlarında akım hatası %25,3, eski başlıkta %31,7 (küçük veri, 3 tohum): [dogrusal_baslik.md](research/dogrusal_baslik.md). Akım her bilinmeyende doğrudan okunabiliyor | a806730, 866af44 |
| G3 | 2 Ocak 2027 | Ölçütler tuttu. İş, 2-4 işin karşılaştırması ve biten arama için Türkçe/İngilizce PDF; aynı işin iki raporu tarih dışında aynı, uyarılar hep ilk sayfada. Yeni paket yok. Gerçek Windows kurulumunda denenmedi | d77eb09, fe68db0, 71a1dc5 |
| E1 | 2 Ocak 2027 | Ölçüt tuttu: 0,5 m levha (1,5/3/6 GHz, λ/10 ve λ/20) otomatik ayarla 1e-3'e 20-47 iterasyonda iner; LU ile fark en çok 0,047 dB (N ≤ 16 936). Kalan sınır: λ/50 ve daha yakın açık levhalar (BS-13) | 8a88904, 9f58fd6, 7d8ef01, 708934b |
