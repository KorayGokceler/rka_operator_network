> **Araştırma notu, bağlayıcı değil.** 2026-12-24 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# Gradyan tabanlı RKA + aerodinamik şekil optimizasyonu: plan

Durum: öneri. Bu plandaki gradyan ve aerodinamik zinciri uygulanmadı. Ayrı olarak, genetik algoritmayla RCS araması
üründe vardır (`backend/app/genetic.py`, `backend/app/optimize.py`). Ölçülmüş sayılar "ölçüldü", diğerleri "öngörü" diye işaretli.

## 1. Hedef

Şekil parametreleri p verildiğinde RKA'yı, sürüklemeyi ve **ikisinin de p'ye göre türevini** veren bir zincir; bunun üstünde
kısıtlı bir optimizasyon; sonunda **gerçek çözücülerle doğrulama**.

    min_p   J_rka(p)
    kısıt   C_D(p) <= eps            (eps taranır -> Pareto eğrisi)
            C_L(p) = C_L*            (sabit taşıma; hücum açısı da değişken)
            statik marj, iç hacim, kalınlık alt sınırları
            ağ kalitesi, parametre sınırları, eğitim verisine uzaklık (güven bölgesi)

* `J_rka`: seçilen açı, frekans ve polarizasyonlarda doğrusal sigma'nın ortalaması, dB olarak. En kötü açı önemliyse yumuşak
  maksimum (p-norm). Düz maksimum kullanılmaz, türevi süreksizdir.
* Ağırlıklı toplam yerine eps kısıtı: Pareto eğrisinin içbükey kısımlarını da bulur.

## 2. Bugün ne var, ne eksik?

| Halka | Dosya | Türev |
|---|---|---|
| p -> köşe noktaları | `python/rka_py/geometry/morph.py` | numpy; formüller türevli, torch'a taşınmalı |
| köşeler -> öznitelikler | `surrogate/rka_surrogate/features.py` | numpy; keskin kenar uzaklığı ve `is_sharp` parçalı |
| komşuluk, token ve anchor seçimi | `data.py` | ayrık; optimizasyon boyunca **sabit tutulur** |
| ağ -> akım -> uzak alan -> sigma | `abupt.py`, `farfield.py` | torch; çıkarım yolu `no_grad`, türevli bir yol eklenmeli |
| gerçek çözücü (CFIE, MLFMA) | `core/`, `apps/` | türev yok; sonlu fark, ileride adjoint |
| aerodinamik | yok | yok |
| optimizasyon | genetik algoritma (`backend/app/optimize.py`); gradyan tabanlı yok | gradyan yok |

Ağ bağlantısının tasarımlar arasında sabit olması büyük avantaj: köşe noktaları p'nin düzgün bir fonksiyonu.

## 3. Aşamalar

Her aşama bir **geçiş ölçütüyle** biter; tutmazsa sonrakine geçilmez. Ölçütlerdeki eşikler öneridir.

### Aşama 0 - Basit yöntemle uçtan uca (yeni sinir ağı yok)
* p veya geometri girdili GP (Kriging): türevi analitik. Küçük sette (N = 2,9 bin, 2-3 GHz) 40 tasarımla RKA göreli hatası
  %1-1,5 (ölçüldü); 10-15 GHz setinde bilinmiyor.
* Aynı optimizasyon kodunda mevcut AB-UPT, türevi **sonlu farkla**: 5 parametrede 10 ek tarama.
* Çıktı: J_rka için en iyi tasarım, çözücüyle doğrulanmış.
* **Geçiş:** çözücünün gördüğü iyileşme, tahmin edilenin en az %70'i. Büyük sette GP ile AB-UPT karşılaştırması yazılmış.

### Aşama 1 - Aerodinamik
* 1a. Türevlenebilir girdap kafes yöntemi (VLM) + sürtünme bağıntısı: C_L, indüklenen sürükleme, C_m, statik marj. Hızlı,
  optimizasyonun içinde koşar. **Şok, ayrılma ve kalınlık etkisini görmez**; yalnız ses altı ve küçük hücum açısı.
* 1b. Doğrulama: Euler/RANS (ör. SU2). SU2'nin kendi ayrık adjoint'i var; yüksek doğruluklu türev gerektiğinde kullanılır.
* 1c. (isteğe bağlı) Aynı AB-UPT mimarisi yüzey basıncı için eğitilir; mimari zaten araç aerodinamiği için geliştirildi.
* **Geçiş:** VLM ile RANS 10-15 tasarımda C_L ve C_D'yi aynı sırada diziyor (Spearman >= 0,9).

### Aşama 2 - Yeterli tasarım serbestliği
* Bugünkü 5 parametre (ok açısı, açıklık, kuyruk eğimi, burun boyu, gövde genişliği) aerodinamik için dar: burulma, veter ve
  profil kalınlığı yok. Hedef 12-20 parametre; ya `morph.py`'ye yeni alanlar ya da serbest biçim deformasyonu (FFD).
* Parametre sayısı artınca sonlu fark pahalanır; Aşama 3 burada gerekli olur.
* Eğitim verisi yeniden üretilir. Tasarım başına 362 yerine 19 uyarım çözmek maliyeti yaklaşık %6'ya indirir (ölçülen
  sürelerden). Bunun yeterliliği **az veri deneyiyle** önce doğrulanmalı.

### Aşama 3 - Uçtan uca gradyan
1. `morph.py` ve `features.py` için torch sürümü; numpy ile fark < 1e-6.
2. Komşuluk ve anchor'lar bir referans tasarımda sabitlenir, her güven bölgesi adımında yenilenir.
3. `is_sharp` sabit; `d_sharp` en yakın kenar indeksi sabitlenerek türevlenir.
4. Akım parçalı üretilir: önce sigma ve d(sigma)/dI, sonra parça parça geri yayılım (bellek sınırlı kalır).
* **Doğrulama 1 (kod):** otomatik türev = modelin sonlu farkı, bağıl fark < 1e-3.
* **Doğrulama 2 (fizik):** model gradyanı ile **çözücünün** merkezi farkı, 5 tasarımda. Çözücü toleransı 1e-3 olduğundan
  adım yeterince büyük seçilir (parametre aralığının %5-10'u) ve adım taraması yapılır.
* **Geçiş:** iki gradyan arasındaki açının kosinüsü >= 0,8. **Değeri iyi tahmin eden bir modelin türevi kötü olabilir;**
  projenin en büyük teknik riski budur. Tutmazsa: türev etiketli eğitim ya da Aşama 5.

### Aşama 4 - Optimizasyon döngüsü
1. 20-50 farklı başlangıç noktası (RKA'nın çok sayıda yerel minimumu var), SLSQP veya IPOPT.
2. Güven bölgesi: eğitim verisinden uzaklaşan ya da model topluluğunun anlaşamadığı adım reddedilir.
3. En iyi 5-10 aday çözücüyle hesaplanır, eğitime eklenir, model ince ayarlanır. 3-5 tur.
4. Taban çizgileri: rastgele arama, GP + aynı döngü, yalnız çözücü ile aynı bütçe.
* **Geçiş:** son tasarımların tamamı RKA'da MLFMA, aerodinamikte RANS ile doğrulanmış; Pareto eğrisi **çözücü sayılarıyla** çizilmiş.

### Aşama 5 - Çözücü adjoint'i (gerekirse)
* A x = b için A^T l = dJ/dx çözülür; türev, parametre sayısından bağımsız olarak **bir ek çözüm** ister, sonra her parametre için
  yalnız matris-vektör çarpımı gerekir.
* Kapalı cisimde CFIE kullanıyoruz ve matris simetrik değil; MLFMA'ya transpoze çarpım eklenmeli.

## 4. Hesap bütçesi (tasarım başına 33 çekirdek-saat ölçüldü; toplamlar öngörü)

| İş | Tam çözüm eşdeğeri | Çekirdek-saat | 224 çekirdekte |
|---|---|---|---|
| Aşama 0 doğrulama | 10 tasarım | 330 | ~1,5 saat |
| Aşama 3 gradyan kontrolü (5 nokta x 10 çözüm, 5 parametre) | 50 tasarım | 1.650 | ~7,5 saat |
| Aşama 2 verisi: 300 eğitim (19 uyarım) + 20 tam test | ~39 tasarım | ~1.300 | ~6 saat |
| Aşama 4: 5 tur x 10 aday | 50 tasarım | 1.650 | ~7,5 saat |

Kuyruk ve RANS hesapları dahil değildir. 300 eğitim tasarımı varsayımdır.

## 5. Riskler ve sınırlar

| Risk | Önlem |
|---|---|
| Optimizasyon modelin hatasını sömürür | güven bölgesi, topluluk, her turda çözücü doğrulaması |
| Kazanç model hatasından küçük (ort. göreli hata %14,9; phi polarizasyonunda %20,0, ölçüldü) | önce ailedeki J_rka yayılımı ölçülür; hata yayılımın 1/3'ünden büyükse önce model iyileştirilir |
| Tek kesite aşırı uyum: veri yalnız theta = 90 derece | yükseliş açıları eklenmeden sonuç "yatay kesitte" diye raporlanır |
| 5 parametrede GP yeterli çıkar | kabul edilir; sinir ağı yalnız gerektiği yerde kullanılır |
| Gerçek uçakla fark: tam metal, malzeme ve motor içi ayrıntısı yok | sonuçlar akademik geometri için geçerli sayılır |

## 6. İlk adım

1. 10-15 GHz verisinde J_rka'nın tasarımlar arasındaki yayılımı ve GP'nin hatası (yeni çözüm gerekmez).
2. `surrogate/rka_surrogate/optimize/`: amaç fonksiyonu, kısıtlar, sonlu farklı SLSQP, çoklu başlangıç.
3. Bulunan 10 aday için TRUBA iş listesi ve doğrulama raporu.
