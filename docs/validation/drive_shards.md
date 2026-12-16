# Veri parçası (shard) fiziksel doğrulama raporu

**Soru:** Google Drive'daki `rka/shards/shard_00002_p0.h5` dosyasındaki radar kesit alanı (RKA, σ) ve yüzey akımı
değerleri fiziksel olarak doğru mu, "gerçekten böyle mi çıkmalı"?

**Kısa cevap:** Evet, doğru çıkmaları beklenir. Aynı profilin, aynı uçak ağının (mesh) ve aynı çözücü ayarlarının
yerel olarak bulunan gerçek çözümleri üzerinde yapılan beş bağımsız kontrolün hepsi tutarlı sonuç verdi. Tek bir
çekince var: dosyanın kendisi indirilemedi (aşağıda açıklandı). Bu yüzden içeriği değil, aynı üretim zincirinin
çıktısını doğruladık.

| # | Kontrol | Sonuç | Karar |
|---|---|---|---|
| 0 | Drive dosyasının boyutu ve yapısı | Boyut, "1 tasarım × 9 frekans × 362 uyarım, 19 uyarımda akım" formatıyla 51.7 kB farkla (yalnızca HDF5 başlıkları) birebir uyuşuyor | ✅ (içerik okunamadı ⚠️) |
| 1 | İç tutarlılık: σ'yı kayıtlı akımlardan yeniden hesaplamak | En büyük fark 3·10⁻⁷ dB (PRIME, float64); veri parçası formatında (float32) 1.1·10⁻⁵ dB | ✅ |
| 2 | Fiziksel makullük (simetri, kutuplama, frekans, büyüklük) | Ayna simetrisi ve karşılıklılık (reciprocity) sağlanıyor; tepe yandan (φ = 84°, −16.8 dBsm; PO: 82°, −16.3 dBsm); VV bölge ortalamaları PO'nun 0.1–3.4 dB içinde; HH farkları kenar etkisiyle açıklanıyor | ✅ |
| 3 | Yüzey akımı makul mü? | Aydınlık yüzde akım PO'nun %96–98'i (korelasyon 0.95–0.96); gölgede 10–20 dB daha zayıf; en güçlü akımlar keskin kenarlarda | ✅ |
| 4 | Bağımsız yeniden çözüm (100× sıkı tolerans) | σ farkı en fazla 0.022 dB; akım katsayıları %5–10 farklı | ✅ σ için, ⚠️ akım katsayıları için (bilinen gürültü seviyesi) |
| 5 | Çözücünün kanonik testi: metal küre ↔ Mie (tam analitik çözüm) | Üretim ayarlarıyla, N = 122,880'e kadar ortalama hata 0.03–0.05 dB, en kötü açı 0.25 dB | ✅ |

---

## 0. Hangi veri doğrulandı? (Önemli not)

* Drive dosyası (`shard_00002_p0.h5`, 93,488,847 bayt) Google Drive bağlayıcısıyla **indirilemedi**: bağlayıcı
  10 MB'tan büyük dosyaları indirmiyor ("over Google's 10 MB limit"). Bu kesin bir sınır; tekrar denemek işe yaramaz.
* Bunun yerine, **aynı "large" profilin** gerçek MLFMA çözümleri kullanıldı:
  * `tokstudy/prime10.h5` (10 GHz) ve `tokstudy/prime15.h5` (15 GHz): PRIME uçağının taban geometrisi (morf
    parametreleri = 0), **N = 66,474** RWG bilinmeyen, MLFMA 3 hane, GMRES tolerans 1e-3 — veri parçasıyla aynı
    ayarlar. Bu ağın, veri üretiminin (`rka_py.datagen`) önbelleğindeki taban ağ
    (`prime_s0.0155_e2mm_l8.npz`: 22,160 köşe, 44,316 üçgen) ile **köşe köşe aynı** olduğu kontrol edildi.
    Drive'daki tasarım, bu ağın 5 parametreyle esnetilmiş (morf) halidir; üçgen yapısı (topoloji) aynıdır.
  * `mini/shards/mini.h5`: veri parçası formatında (rka-surrogate) gerçek bir parça, 220 tasarım (küçük profil,
    2–3 GHz, yoğun MoM). Formatın ve üretim zincirinin (çözücü → parça yazıcı) doğruluğunu test etmek için.
  * `perf_ui/shards` altındaki sentetik (sahte σ'lı) dosyalar **kullanılmadı**.
* Drive dosyası hakkında yapılabilen tek doğrudan kontrol boyut hesabıdır (`scripts/drive_size_check.py`):
  "large" profilde 9 frekans, φ = 0–180° (1° adım) × 2 kutuplama = 362 uyarım/frekans, her 20. uyarımda akım →
  19 uyarım (0, 21, 40, 61, …, 360). Bir tasarımın verisi 91,309,978 bayt, ortak topoloji 2,127,168 bayt; toplam
  93,437,146 bayt. Gerçek boyutla fark **51,701 bayt**, bu da mini parçada ölçülen tasarım başına HDF5 başlık payıyla
  (~43.5 kB) aynı mertebede. Yani dosya büyük olasılıkla **tam olarak 1 tasarım** içeriyor, 9 frekansın hepsinin
  akım katsayıları yerinde ve N = 66,474.

## Koordinatlar hakkında bir düzeltme

Uçağın burnu x = 0'da (en küçük x), kuyruğu x ≈ 23 cm'de. Uyarım açısı φ, dalganın **geldiği** yönü gösterir
(docs/CONVENTIONS.md). Dolayısıyla:

* **φ = 0° → dalga +x yönünden, yani arkadan (kuyruk tarafı)** gelir;
* φ = 90° → yandan (sol/sağ kanat ucu yönünden);
* **φ = 180° → önden, burundan** gelir.

"Burun-üstü φ = 0" varsayımı bu çerçevede yanlıştır; burun-üstü bakış φ = 180°'dir.

---

## 1. İç tutarlılık

**Ne demek?** Veri parçasında hem σ (RKA) hem de σ'yı üreten yüzey akımı katsayıları saklanıyor. Akımlardan uzak
alanı, çözücüden bağımsız olarak yazdığımız kendi integral kodumuzla (`scripts/vlib.py`, docs/CONVENTIONS.md
formülü) yeniden hesapladık. İkisi aynı çıkmalı; çıkmazsa ya akımlar ya σ ya da uyarım sıralaması bozuktur.

| Veri | Karşılaştırılan | En büyük fark | Medyan fark |
|---|---|---|---|
| PRIME 10 GHz (`prime10.h5`, 10 uyarım) | eş-kutup σ | 4·10⁻⁸ dB | 1·10⁻⁸ dB |
| PRIME 15 GHz (`prime15.h5`, 10 uyarım) | eş-kutup σ | 3·10⁻⁷ dB | — |
| mini veri parçası (30 tasarım × 3 frekans × 46 uyarım = 4,140) | eş-kutup σ | 1.1·10⁻⁵ dB | 4·10⁻⁷ dB |
| aynı, karmaşık uzak alan F | göreli fark | 1.2·10⁻⁶ | 1·10⁻⁷ |

* 7 noktalı üçgen integrali ile 63 noktalı integral aynı sonucu veriyor (fark 10⁻⁸): yani integralimiz yakınsamış,
  çözücü de aynı kesinlikte hesaplıyor. Tek noktalı (kaba) integral bile yalnızca 0.03 dB farklı.
* Veri parçasındaki 10⁻⁵ dB'lik fark, sayıların float32 (7 hane) saklanmasından geliyor; önemsiz.
* Bu test ayrıca `coeff_exc_index` ↔ σ eşleşmesinin (hangi akım hangi açıya ait) doğru olduğunu gösteriyor;
  yanlış eşleşme dB'ler mertebesinde fark verirdi.

**Karar: ✅** Saklanan σ, saklanan akımlarla birebir tutarlı.

## 2. Fiziksel makullük

### 2a. Simetri — yalnızca gerçekten geçerli olanlar

Uçak sol-sağ (y → −y) aynalı simetriktir (ağ köşeleri aynada en fazla 1.3 mm, medyan 0.06 mm kayıyor — ağ
üreticisi düzensiz üçgen ürettiği için tam değil). Bunun sonuçları:

* σ(φ) = σ(−φ). Veri yalnızca 0–180° kapsadığı için **test edilemez**.
* **Ön-arka simetri yoktur**, bu yüzden σ(φ) ≠ σ(180° − φ) olması **beklenir** (aşağıdaki grafikte de öyle).
* φ = 0° ve 180°'de dalga simetri düzleminin içindedir; bu durumda **çapraz kutuplama (θ→φ) sıfır olmalıdır**.
  Ölçülen: PRIME 10 GHz'de çapraz σ ≈ −82…−86 dBsm, eş-kutup ise −19…−36 dBsm, yani 48–67 dB aşağıda.
  Mini parçada 30 tasarım × 3 frekansta tepe değerin en az 51 dB (medyan 62 dB) altında. Sıfır değil ama sayısal
  gürültü düzeyinde (ağ tam simetrik olmadığı için beklenen) ✅.
* **Karşılıklılık (reciprocity):** geri saçılmada σ_θφ = σ_φθ olmalı (anten "gönder θ, al φ" ile "gönder φ, al θ"
  aynıdır). PRIME 10 GHz: 45°'de −42.76 / −42.67, 90°'de −30.90 / −30.92, 135°'de −44.00 / −43.98 dBsm
  (fark ≤ 0.1 dB). Mini parçada 7,924 noktada medyan 0.05 dB, en kötü 0.54 dB (çok zayıf çapraz kutuplama
  değerlerinde). ✅

### 2b. Açıya göre RKA, Fiziksel Optik ile karşılaştırma

Yerel PRIME çözümleri yalnızca 5 açı içerdiğinden, veri parçasının açı eğrisini görmek için taban geometriyi
10 GHz'de **veri parçasıyla aynı ayarlarla** φ = 0–180°, 6° adımla (31 açı × 2 kutuplama = 62 uyarım, 2 çekirdekte
~20 dk) yeniden taradık. Ortak açılarda (0, 90, 180°) tarama, kayıtlı çözümle 0.0001 dB içinde aynı: çözüm
tekrarlanabilir.

![RKA - açı](img/rka_phi_10ghz.png)

*Gri: Fiziksel Optik tahmini (1° adım). Renkli çizgiler: çözücü (6° adım; dar loblar bu adımda tam çözülmez, bu yüzden
45° ve 135°'deki kayıtlı kareler çizgilerin üstüne düşmeyebilir).*

| Bölge | VV (θ-kutup) ortalama σ | HH (φ-kutup) ortalama σ | PO tahmini |
|---|---|---|---|
| Arkadan, φ = 0–30° | −36.8 dBsm | −29.1 dBsm | −37.0 dBsm |
| Yandan, φ = 60–120° | −22.4 dBsm | −24.1 dBsm | −22.3 dBsm |
| Önden, φ = 150–180° | −32.1 dBsm | −22.6 dBsm | −35.5 dBsm |

* **En güçlü yansıma yandan:** tepe φ = 84°'de (VV −16.8, HH −17.7 dBsm); PO tepeyi φ = 82°'de −16.3 dBsm
  buluyor. Tepenin tam 90°'de değil de 82–84°'de olması, yan yüzeylerin (gövde yanı, eğik dikey kuyruklar) tam
  dik olmamasından kaynaklanıyor; çözücü ve PO aynı yeri gösteriyor.
* **VV'de önden ve arkadan zayıf:** bu yönlerde dalgayı dik gören büyük bir yüzey olmadığı için VV σ yandan
  10–14 dB düşük. HH'de ise önden bakış (−22.6 dBsm) yan bakışla benzer seviyede; sebebi aşağıdaki kenar etkisi.
* **VV, PO ile neredeyse aynı** (bölge ortalamaları 0.1–3.4 dB içinde). **HH** önden/arkadan PO'dan 8–13 dB
  güçlü: yatay alan kanat ve kuyruk kenarlarına paralel olduğundan kenar kırınımı devreye giriyor (bkz. 2d).
* Tarama boyunca karşılıklılık: σ_θφ ↔ σ_φθ medyan 0.02 dB, en kötü 0.13 dB fark; φ = 0/180°'de çapraz kutup
  tepe değerin 65–66 dB altında.

### 2c. Büyüklük mertebesi — el hesabı

* Yandan (φ ≈ 90°) en güçlü yansıma gövde yan yüzeyinden ve dikey kuyruklardan gelir. Gövdeyi yarıçapı ~1.5 cm,
  düz kısmı ~5 cm olan bir silindir sayarsak σ ≈ 2π·a·L²/λ ≈ 2π·0.015·0.05²/0.03 ≈ 0.008 m² ≈ **−21 dBsm**
  (10 GHz). Çözücü φ = 90° VV için **−22.0 dBsm** veriyor. Kaba bir hesap için çok iyi uyum.
* Fiziksel Optik (yalnızca aydınlık yüzlerden ayna yansıması, kenar kırınımı yok) φ = 0 / 90 / 180°'de
  −36.5 / −23.7 / −31.7 dBsm veriyor; çözücü VV için −36.3 / −22.0 / −28.7 dBsm. Aradaki 0–3 dB fark,
  PO'nun ihmal ettiği kenar etkilerinden beklenen düzeydedir.
* Ölçek: bu bir **ölçekli model** (gerçek uçağın 0.0155 katı, boy 23 cm). −20…−40 dBsm (0.01–0.0001 m²)
  değerleri bu boyut ve 10–15 GHz için doğru mertebe.

### 2d. Kutuplama farkı ve frekans eğilimi

* PO'ya göre geri saçılmada iki kutuplama **aynı** σ'yı verir; gerçek farkı kenarlar yaratır. Burundan bakışta
  (φ = 180°) HH (φ-kutup) σ = −19.1 dBsm, VV −28.7 dBsm: HH 9.6 dB güçlü. Sebebi: HH'de elektrik alan yatay, yani
  kanat hücum kenarlarına paralel; kenara paralel alan kenarda güçlü akım ve güçlü kırınım üretir (bilinen
  davranış). Menzil profili (aşağıda) bu fazlalığın gövdenin 8 cm ve 11–15 cm derinliğinden, yani hava alığı/kanat
  kökü ve kanat hücum kenarı bölgesinden geldiğini gösteriyor. Düz plakaya benzemeyen, kenarı bol bir hedefte
  beklenen bir sonuç.
* Frekans 10 → 15 GHz: yandan VV −22.0 → −19.1 dBsm (+2.9 dB). Silindir için beklenen ∝ f (+1.8 dB), düz plaka
  için ∝ f² (+3.5 dB): arada, makul. HH yandan −28.3 → −19.9 dBsm (+8.4 dB) daha hızlı artıyor; 10 GHz'de HH
  bu açıda kenar etkileşimleriyle kısmen sönüyor. Arkadan bakışta (yansıtıcı büyük yüz yok) artış yok
  (VV −36.3 → −37.6 dBsm); önden bakışta σ artıyor (VV −28.7 → −24.9, HH −19.1 → −16.9 dBsm), burada dalgayı dik
  gören küçük hava alığı yüzeyleri var.
* Ara açılarda (45°, 135°) tek açıdaki değer frekansla ±5–11 dB zikzak yapıyor (ör. VV 45°: −47.3 → −36.3 dBsm).
  Loblar frekansla yer değiştirdiği için bu normaldir; tek bir açıdaki değer yerine bölge ortalamasına bakmak gerekir.

![Menzil profili](img/menzil_profili_10ghz.png)

*Menzil profili: gövdenin hangi derinliğinden ne kadar yansıma geldiği (burundan bakış, 10 GHz). Toplam değerler
saklanan σ ile aynı (−28.7 / −19.1 dBsm).*

**Karar: ✅** Simetri, karşılıklılık, büyüklük, yön ve kutuplama davranışı fiziksel beklentiyle uyumlu.

## 3. Yüzey akımı makul mü?

**Ne demek?** Kayıtlı RWG katsayılarından her üçgendeki akım vektörü J hesaplandı (backend'deki
`triangle_currents` ile aynı formül) ve Fiziksel Optik akımı ile karşılaştırıldı: aydınlık (dalgayı gören ve önü
kapalı olmayan) yüzde J_PO = 2 n̂ × H_gelen, gölgede 0. Grafiklerde akım 2|H_gelen| ile normalize edildi
(0 dB = PO'nun dik gelişte verdiği değer).

| Durum | Aydınlık yüz: medyan \|J\|/\|J_PO\| | karmaşık korelasyon | Gölge yüz: medyan \|J\| | En güçlü %1 akımda kenar üçgeni payı |
|---|---|---|---|---|
| 10 GHz, φ = 90° (yandan), VV | **0.96** (10–90 %: 0.78–1.32) | **0.95** | −10 dB | %34 (ağın %8'i; 4.2 kat) |
| 15 GHz, φ = 90°, VV | **0.98** (0.79–1.14) | **0.96** | −13 dB | %35 (4.4 kat) |
| 10 GHz, φ = 180° (önden), HH | 1.69 (yalnız 225 üçgen) | 0.82 | −20 dB | %59 (7.3 kat) |
| 15 GHz, φ = 180°, HH | 1.51 | 0.83 | −16 dB | %58 (7.1 kat) |

Yorum:

* **Aydınlık yüz:** Geniş, düz ve dalgayı dik gören yüzlerde (yandan bakış) çözücünün akımı PO ile hem büyüklük hem
  faz olarak örtüşüyor (%96–98, korelasyon 0.95). Bu, PO'nun geçerli olduğu yerde tam beklenen sonuç.
* **Gölge yüz:** PO'ya göre akım 0'dır; gerçekte kenarlardan dolanan (sürünen/kırınan) dalgalar küçük bir akım
  bırakır. Ölçülen −10…−20 dB tam bu davranış. Frekans arttıkça gölge karanlıklaşıyor (yandan bakışta
  −10 → −13 dB), bu da fiziğe uygun.
* **Kenarlar:** En güçlü %1'lik akımların %21–66'sı ağın yalnızca %8'ini oluşturan keskin kenar üçgenlerinde
  (2.5–8 kat fazla). HH'de (alan kenara paralel) bu yoğunlaşma daha güçlü. Kenarda akımın yükselmesi (kenar
  tekilliği) bilinen bir fiziksel olgudur; bu artış, PO'nun yakalayamadığı kısımdır.
* **Önden bakışta** dik gören yüz çok az (225 üçgen: hava alığı kapakları ve burun çevresi). Orada akım PO'dan
  1.5–1.7 kat büyük: hava alığının oluşturduğu köşe/çukur bölgede çoklu yansıma beklenir, PO bunu içermez.
* Grafiklerdeki **PO görünümü** gövdenin teğete yakın (sıyırma açılı) bölgelerinde benekli görünüyor; bu, PO'nun
  aydınlık/gölge ayrımının sıyırma açısında tanımsız olmasından (ve bizim basit görünürlük testimizden) kaynaklanıyor,
  çözücüden değil. Bu yüzden istatistiklerde yalnızca dalgayı belirgin şekilde gören (geliş açısı < 60°) üçgenler
  kullanıldı.

![Yüzey akımı 10 GHz](img/akim_10ghz.png)

![Yüzey akımı 15 GHz](img/akim_15ghz.png)

*Her satırda: çözücünün akımı (dalganın geldiği taraftan), aynı görünümde PO akımı, arka (gölge) taraftan çözücü
akımı ve üçgenlerin akım dağılımı.*

**Karar: ✅** Akım dağılımı, aydınlık/gölge/kenar davranışıyla fiziksel olarak beklenen şekilde.

## 4. Bağımsız yeniden çözüm (10 GHz)

**Ne demek?** Veri parçası "hızlı" ayarlarla üretiliyor (MLFMA 3 hane, GMRES kalıntı toleransı 1e-3). Aynı ağı
(PRIME taban, N = 66,474) 10 GHz'de çok daha sıkı ayarlarla yeniden çözdük: **MLFMA 5 hane, yakın alan double
precision, GMRES toleransı 1e-5** (100 kat sıkı). 3 açı × 2 kutuplama = 6 uyarım, 2 çekirdekte 15 dakika (her uyarım
166–193 iterasyon, kayıtlı çözümde 48–69). Sonra kayıtlı (hızlı ayarlı) çözümle karşılaştırdık.

| φ | kutup | σ kayıtlı (dBsm) | σ sıkı (dBsm) | fark (dB) | akım katsayıları göreli fark |
|---|---|---|---|---|---|
| 0° (arka) | VV | −36.295 | −36.296 | +0.001 | %6.8 |
| 0° | HH | −34.278 | −34.260 | −0.018 | %6.3 |
| 90° (yan) | VV | −21.968 | −21.973 | +0.006 | %9.0 |
| 90° | HH | −28.264 | −28.260 | −0.004 | %10.2 |
| 180° (ön) | VV | −28.681 | −28.703 | +0.022 | %4.6 |
| 180° | HH | −19.098 | −19.087 | −0.011 | %7.0 |

* **σ:** en büyük fark **0.022 dB**, medyan 0.008 dB. RKA etiketleri pratikte kesin. ✅
* **Akım katsayıları:** %5–10 (medyan %7) farklı. Bu beklenen bir durum: GMRES 1e-3 toleransı "denklemi binde bir
  hatayla sağla" demektir; uzak alan (σ) bu hatalara karşı çok duyarsız, tek tek katsayılar ise daha duyarlıdır.
  Sonuç: veri parçasındaki **akım etiketlerinin yaklaşık %7'lik bir sayısal gürültüsü vardır**. Vekil model (surrogate)
  akım hatasını bu seviyenin altına indirmeye çalışmanın anlamı yok; akım metriklerinde %5–10 "taban" kabul
  edilmeli. ⚠️ (hata değil, bilinen sınır)
* Çapraz kutuplama φ = 0/180°'de (−82…−86 dBsm, sıfır olması gereken değer) iki çözüm arasında ~1 dB oynuyor:
  sayısal gürültü tabanı; eş-kutuptan 50+ dB aşağıda olduğu için önemsiz.
* Morf edilmiş Drive tasarımı yeniden çözülemedi, çünkü tasarımın parametreleri (dosya okunamadığı için) bilinmiyor
  ve karşılaştırılacak kayıtlı değer elimizde yok. Taban tasarım aynı ağ yapısı ve aynı ayarlarla temsilcidir.

**Karar: ✅** (σ) / ⚠️ (akım katsayıları için %7 gürültü tabanı).

## 5. Çözücünün kanonik testi: metal küre ↔ Mie serisi

**Ne demek?** Metal (PEC) kürenin saçılmasının tam analitik çözümü (Mie serisi) vardır; çözücünün doğruluğunu
ölçmek için standart testtir. 10 cm yarıçaplı küreyi, veri üretimiyle aynı yoğunlukta (kenar ≈ λ/10) ağladık ve
**üretim ayarlarıyla** (MLFMA 3 hane, GMRES 1e-3) iki boyutta çözdük, tüm bistatik açılar (0–180°, E ve H düzlemi):
8 GHz (ka = 16.8, N = 30,720, 14 s) ve **15 GHz (ka = 31.4, N = 122,880, 44 s)**. İkincisi, kenar uzunluğu (1.9 mm,
λ/10.5) ve bilinmeyen sayısı bakımından uçak veri parçasından (2 mm, N = 66,474) daha zorlu bir durumdur.

| Test | Ortalama \|hata\| | En büyük \|hata\| |
|---|---|---|
| MLFMA, ka = 16.8 (8 GHz), E-düzlemi | 0.05 dB | 0.25 dB (derin bir sıfır noktası yakınında) |
| MLFMA, ka = 16.8 (8 GHz), H-düzlemi | 0.04 dB | 0.11 dB |
| MLFMA, ka = 31.4 (15 GHz, N = 122,880), E-düzlemi | 0.04 dB | 0.21 dB |
| MLFMA, ka = 31.4 (15 GHz, N = 122,880), H-düzlemi | 0.03 dB | 0.09 dB |
| Yoğun MoM, ka = 6.3 (`tokstudy/sph.h5`, monostatik) | 0.03–0.05 dB | 0.05 dB |

![Küre ve Mie, 8 GHz](img/kure_mie_8ghz.png)

![Küre ve Mie, 15 GHz](img/kure_mie_15ghz.png)

*Hatalar, Mie değerinin tepe değere göre 40 dB'den daha derin olmadığı açılarda hesaplandı (derin sıfır noktalarında dB farkı anlamsızlaşır).*

**Karar: ✅** Çözücü, analitik çözümü desibelin yüzde birkaçı kadar yakalıyor.

---

## Sonuç: "RKA ve yüzey akımı gerçekten böyle mi çıkmalı?"

**Evet.** Kısaca:

1. **Çözücü doğru çalışıyor:** analitik çözümü bilinen kürede hata ~0.05 dB.
2. **Veri tutarlı:** saklanan σ, saklanan akımlardan yeniden hesaplandığında birebir aynı çıkıyor (10⁻⁵ dB).
3. **Ayarlar yeterli:** 100 kat sıkı ayarla yeniden çözünce σ en fazla 0.02 dB değişiyor.
4. **Fizik doğru:** ayna simetrisi ve karşılıklılık sağlanıyor; büyüklükler PO ve el hesabıyla aynı mertebede;
   yandan bakışta güçlü, VV'de önden/arkadan zayıf yansıma; kutuplama farkları kenar etkileriyle açıklanıyor; akım aydınlık
   yüzde PO ile örtüşüyor, gölgede zayıf, kenarlarda yoğun.

Çekinceler:

* Drive dosyasının **içeriği** doğrudan okunamadı (bağlayıcının 10 MB sınırı). Doğrulanan, aynı profil + aynı ağ +
  aynı çözücü ayarlarıyla üretilmiş yerel gerçek çözümler ve aynı formattaki gerçek bir parçadır. Drive
  dosyasının boyutu bu formatla birebir uyumlu. Dosyanın kendisini kesin doğrulamak için dosya yerel diske
  kopyalanıp `scripts/check1_shard.py <dosya>` çalıştırılabilir (birkaç dakika sürer).
* Akım katsayılarında %5–10'luk sayısal gürültü vardır (σ'da yoktur). Vekil modelin akım hatası
  değerlendirilirken bu taban dikkate alınmalı.
* Burun-üstü bakış bu koordinat sisteminde **φ = 180°**'dir (φ = 0° kuyruk tarafı).

## Yöntem ve tekrar üretme

Tüm betikler `scripts/` altında; yalnızca numpy/h5py/matplotlib kullanır ve çözücünün kendi uzak alan kodundan
bağımsızdır. Hesaplamalar en fazla 2 iş parçacığıyla yapıldı. Betikler, `out/` ve `img/` alt dizinleri olan bir çalışma dizininden
`python -I scripts/<betik>.py ...` şeklinde çalıştırılır; `rka_py` paketini deponun `python/` dizininden bulur.

| Betik | İşlev |
|---|---|
| `vlib.py` | Ortak araçlar: RWG uzak alan integrali (1/7/63 nokta), üçgen akımı, PO akımı ve görünürlük (z-buffer), PO σ |
| `check1_result.py` | Kontrol 1, çözücü sonuç dosyaları (`rka-result`) |
| `check1_shard.py` | Kontrol 1 + karşılıklılık + φ = 0/180° çapraz kutup, veri parçası (`rka-surrogate`) |
| `drive_size_check.py` | Drive dosyasının boyutunun formatla karşılaştırması |
| `po_sweep.py`, `plot_sweep.py` | Kontrol 2: PO σ(φ) ve çözücü taraması grafiği |
| `range_profile.py` | Menzil profili (yansıma nereden geliyor) |
| `check3_currents.py`, `edge_share.py` | Kontrol 3: akım ↔ PO, kenar yoğunlaşması |
| `check4_resolve.py` | Kontrol 4: sıkı ayarlı yeniden çözümle karşılaştırma |
| `make_sphere.py`, `check5_sphere.py` | Kontrol 5: küre ağı ve Mie karşılaştırması |

Çözücü işleri (`rka_solve --config <job.json> --output <out.h5> --threads 2`):
sıkı referans `ref10_tight.json`, tarama `sweep10.json`, küre `sph_l5_8ghz.json` / `sph_l6_15ghz.json` (`scripts/jobs/` altında;
ağ dosyası yolundaki `WORKDIR` yer tutucusu yerel dizinle değiştirilmelidir). Sayısal sonuçların tamamı
`results/*.json` dosyalarındadır. Hiçbir `.h5` verisi depoya eklenmedi.


## Ek: Austin ölçümüyle karşılaştırma (temel PRIME, 2,58 GHz)

Austin RCS Benchmark Suite (UT Austin CEM grubu) bu uçak için **ölçüm** ve **referans simülasyonu** yayımlıyor
(kapalı kanallı PRIME, ölçek modeli; 2,58 / 5,12 / 7,0 / 10,25 GHz; θ = 90°, φ 0–180°, VV ve HH; yalnızca σ, yüzey
akımı yok). Temel (morph'suz) PRIME'ı 2,58 GHz'de bizim çözücüyle (MoM, λ/10 ağ, N ≈ 10,6 bin) çözüp karşılaştırdık.

| | Austin referansı | Austin ölçümü |
|---|---|---|
| VV (σθθ) | **0,51 dB** | **0,86 dB** |
| HH (σφφ) | **0,63 dB** | **0,77 dB** |

(Austin ölçütü: iki eğri de max(ref) − 80 dB'de kırpılır, φ boyunca ortalama |fark|.) Kabul ölçütü ≲ 1 dB: ✅

**Açı kuralı:** Austin'de φ = 0° burundan gelen dalga; bizim çerçevede (IGES, burun en küçük x'te) φ = 0° kuyruk,
180° burun. Karşılaştırmada φ_bizim = 180° − φ_Austin kullanılmalı; bu dönüşüm yapılmazsa eğriler ayna görüntüsü olur
ve hata yapay olarak 3,5–5 dB çıkar (`rka_py.datagen.baseline.load_austin` artık dönüşümü yapıyor).

![Austin karşılaştırması 2,58 GHz](img/austin_2p58_karsilastirma.png)

Yeniden üretmek: `python -m rka_py.datagen.baseline --freq-ghz 2.58 --out baseline_2p58 --threads 4` (yaklaşık
birkaç dakika, 4 çekirdek). 5,12 / 7 / 10,25 GHz aynı komutla, daha uzun sürer.

### Ek 2: 5,12 GHz karşılaştırması, bilinmeyen sayısı ve yakınsama hatası

**Bilinmeyenler nasıl oluşuyor?** Her bilinmeyen, iki üçgenin ortak kenarına oturan bir RWG akım fonksiyonudur.
Kapalı yüzeyde N = 1,5 × üçgen sayısı. Ağı Gmsh, Austin'in CAD modelinden (`prime_s0.0155_healed.brep`) üretiyor.
Verdiğimiz hedef yalnızca **en uzun kenar** sınırıdır. Gmsh eğri ve keskin bölgelere (burun, kanat kenarları,
kanal girişi) çok daha küçük üçgenler koyar. Bu yüzden ortalama kenar hedefin 2–5 katı küçüktür ve hedefi küçültmek
N'i yavaş büyütür (hedef 4 kat küçülünce N yaklaşık 3,6 kat artar).

**Austin referansı nasıl çözülmüş?** Referans, UT Austin'in ARCHIE-AIM çözücüsüyle hesaplanmış. Bu, FFT ile
hızlandırılmış bir yüzey integral denklemi çözücüsü, yani yöntem olarak bizimkine benzer. Tanım PDF'i ağ ve tolerans
bilgisi vermiyor. Bir kaynağa göre Austin'in bu uçak için yayımladığı en ince "BC" ağı 80 214 üçgendir
(yaklaşık 120 bin bilinmeyen). Bu bilgi doğrulanmadı; ilgili siteler bu ortamdan erişilemedi.

**Yakınsama çalışması** (θ = 90°, φ 0–180° 1° adım, CFIE α = 0,5, 4 çekirdek). Hata, Austin ölçütüyle dB
cinsinden verilmiştir. Ortalama kenar λ cinsindendir.

| f (GHz) | Hedef kenar (mm) | N | Ort. kenar | Çözücü | Süre | Ort. iter. | VV–ref | VV–ölç | HH–ref | HH–ölç |
|---|---|---|---|---|---|---|---|---|---|---|
| 2,58 | 11,62 | 10 608 | λ/43 | LU | 0,6 dk | – | 0,51 | 0,86 | 0,63 | 0,77 |
| 2,58 | 7,75 | 14 223 | λ/48 | LU | 1,2 dk | – | 0,24 | 0,64 | 0,36 | 0,56 |
| 2,58 | 5,86 | 18 402 | λ/52 | LU | 2,0 dk | – | 0,18 | 0,58 | 0,29 | 0,47 |
| 2,58 | 3,90 | 27 585 | λ/59 | MLFMA üretim | 107 dk | 77 | 0,19 | 0,53 | 0,22 | 0,42 |
| 5,12 | 5,86 | 18 402 | λ/26 | LU | 2,1 dk | – | 0,44 | 1,00 | 0,90 | 1,18 |
| 5,12 | 5,86 | 18 402 | λ/26 | MLFMA üretim | 24 dk | 73 | 0,44 | 1,00 | 0,90 | 1,19 |
| 5,12 | 5,86 | 18 402 | λ/26 | MLFMA sıkı | 89 dk | 201 | 0,44 | 1,00 | 0,89 | 1,18 |
| 5,12 | 3,90 | 27 585 | λ/30 | MLFMA üretim | 25 dk | 45 | 0,21 | 0,93 | 0,55 | 0,95 |
| 5,12 | 2,93 | 38 439 | λ/33 | MLFMA üretim | 69 dk | 75 | **0,16** | 0,95 | **0,41** | 0,86 |

Çözücü ayarları:
- **Üretim:** veri üretimindeki ayar; GMRES tol 1e-3, 3 basamak, tek duyarlıklı yakın alan.
- **Sıkı:** tol 1e-5, 5 basamak, çift duyarlıklı yakın alan.

![Austin hatası vs N](img/austin_yakinsama.png)

![5,12 GHz karşılaştırma](img/austin_5p12_karsilastirma.png)

**Bulgular**

1. **Ağ hatası baskın.** Ağ inceldikçe Austin referansıyla fark iki frekansta da düşüyor:
   - 2,58 GHz VV: 0,51 → 0,18 dB.
   - 5,12 GHz HH: 0,90 → 0,41 dB.

   En ince ağlarda fark VV için 0,16–0,19 dB, HH için 0,22–0,41 dB. Kalan farkın büyük kısmı iki çözücünün
   yöntem ve ağ farkından gelir.
2. **İterasyon hatası ihmal edilebilir.** 5,12 GHz'de aynı ağ üzerinde:
   - LU ile sıkı MLFMA arasındaki σ farkı ortalama 0,002–0,003 dB (en çok 0,05 dB).
   - Üretim ayarı ile sıkı ayar arasındaki fark ortalama 0,01 dB. En büyük fark 0,5 dB'dir ve yalnızca derin
     sıfırlarda görülür.

   Austin hatası üç ayarda da aynı. (Not: σ'da ihmal edilebilen bu iterasyon hatası, katsayılarda yaklaşık
   %7 göreli fark yaratıyor; bkz. Bölüm 4.)
3. **Ölçüme olan fark** 2,58 GHz'de 0,4–0,5 dB'ye, 5,12 GHz'de 0,9 dB civarına iniyor ve ağla birlikte
   daha fazla düşmüyor. Bu farkın kaynağı ölçüm belirsizliği ve model toleranslarıdır.
4. **Çok ince ağda düşük frekans sorunu.** 2,58 GHz'de 38 bin bilinmeyenli ağda (ortalama kenar ≈ λ/66) GMRES,
   400 iterasyonda 1e-3 hedefine inemedi (kalan hata yaklaşık 3e-3; açı başına 150 s). Bu, integral denklemin
   aşırı sık ağda kötü koşullanmasıdır. Bu çözüm durduruldu ve tabloda yer almıyor.
5. **Eğitim verisi için sonuç.** Eğitim ağı (2 mm hedef, ortalama kenar 1,4 mm) 10–15 GHz'de ortalama
   λ/21–λ/14'e karşılık gelir. Bu, burada ölçtüğümüz en kaba 5,12 GHz ağından (λ/26, HH 0,9 dB) daha kabadır.
   Bu yüzden eğitim etiketlerinin yakınsamış bir çözümden HH için ≳ 1 dB sapması olası. Bu, vekil modelin
   σ hatası için bir alt sınırdır. Kesin değer için aynı yakınsama çalışmasının 10,25 GHz'de de yapılması gerekir.

Yeniden üretmek:
- Ağ çalışması: `scripts/austin_study.py <çıktı> <austin_ref_dizini> <önbellek> [koşu adları]`.
  `RKA_SOLVER_PATH` tanımlı olmalı.
- Tablo ve grafikler: `scripts/austin_analyze.py <kök>`.
- Sayısal sonuçlar: `results/austin_study.json`.

Kaynaklar:
- [UT Austin PRIME benchmark sayfası](https://lucernhammer.tripointindustries.com/benchmark_data/AustinCEMBenchmarks/aircraft/aircraft.html)
- [Kelley doktora tezi](https://repositories.lib.utexas.edu/server/api/core/bitstreams/c4bd3acd-f78d-4dc7-aac2-6bf3dda3813d/content)
- [Altair Feko doğrulama raporu](https://altair.de/docs/default-source/resource-library/altair_feko_rcs_validation_whitepaper_sept2023.pdf?sfvrsn=37480676_2)
- [ISAE 2023 test durumu](https://websites.isae-supaero.fr/IMG/pdf/ws_isae2023_testcase3-2.pdf)

### Ek 3: large_v1 shard kontrolü (task 30, d000120–d000123) ve doğrulama bölümü

TRUBA'dan gelen dört dosya (`shard_00030_p0..p3.h5`, her biri 93,5 MB, birer tasarım) tek tek okundu:

| Kontrol | Sonuç |
|---|---|
| Biçim | `rka-surrogate` v1, profil `large`, ortak topoloji (N = 66 474 RWG, 44 316 üçgen) |
| Frekans / uyarım | 9 frekans (10–15 GHz, 0,625 GHz adım) × 181 φ (0–180°, 1°) × 2 pol = 362 uyarım; `label_mask` 3258/3258 dolu |
| σ ve F | hepsi sonlu; σ = 4π\|F\|² (bağıl fark < 1,1e-7); eş-pol σ −77 … −14 dBsm |
| Çözücü | GMRES iterasyon 26–71 (400 sınırına hiç ulaşılmadı), en büyük bağıl artık 1,0e-3; frekans başına 700–1000 s |
| Akım katsayıları | 9 × 19 uyarım (φ = 0, 10, …, 180°; θ/φ pol dönüşümlü), sonlu, sıfır satır yok |
| Katsayı → uzak alan | depolanan akımlardan hesaplanan F, kayıtlı F ile aynı (bağıl hata < 5e-6, en fazla 0,0001 dB) |
| Eğitim yükleyicisi | `RcsDataset` 4 tasarım × 9 frekans = 36 öğe; öğe başına 32 uyarım, 8 akım uyarımı; değerlendirmede 362 uyarım |

`large_v1` manifestinde yalnızca train / test / ood bölümleri var; val bölümü yok. Bu yüzden eğitim doğrulamasız
çalışıyor ve `val/coef_rel` izlenemiyordu. `data.val_fraction` eklendi: train tasarımlarından, kimliğin
SHA-1 özetine göre sabit bir oran val'e ayrılır. Ayrım her çalıştırmada ve her süreçte aynıdır. Arayüz hazır
ayarlarında ve `sweeps/prime_akim.yaml` dosyasında oran 0,1'dir. Şu anki 142 tasarımın 15'i val'e, 127'si train'e
düşer. 200 train tasarımının tamamı gelince oran 20 val / 180 train olur.
