> **Araştırma notu, bağlayıcı değil.** 2026-12-10 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# RKA Neural Operator — Uyarlama Planı

Kaynak: [`KorayGokceler/rf_cavity_neural_operator`](https://github.com/KorayGokceler/rf_cavity_neural_operator)
(commit `48c60b6`). Hedef: geometriden **monostatik RKA haritasını** σ_pp(φ, f) tahmin eden, tasarım keşfinde
(Pareto taraması, duyarlılık, tolerans) tam dalga çözücünün yerine geçen bir operatör ağı.

---

## 0. Hedef rejim: MLFMA'nın yerine geçmek (büyük N)

Surrogate'ın asıl kullanım yeri **bilinmeyen sayısının büyük olduğu (N ≈ 100 bin – 1 milyon) ve her açının ayrı bir
MLFMA/GMRES çözümü gerektirdiği** problemlerdir. 18k'lık MoM ailesi yalnızca yöntemi geliştirmek için pilottur.
Sonuçları:
- **Eğitim verisi MLFMA'dan gelir** (TRUBA, `large` profili): pahalı → az tasarım, seyrek açı (2°), çok sadakatli
  eğitim (bol PO + az MLFMA). Elektriksel boyutta dışa genelleme güvenilmez: eğitim, hedef boyutta yapılır.
- **Token azaltma:** faz çıkarımından sonra akım zarfı λ ölçeğinde yavaş değişir → ağ **seyrek bir model ağında**
  (λ/3–λ/5 ya da sabit token bütçesi) çalışır, sabit seyrek bir interpolasyon operatörü zarfı N ince RWG katsayısına
  taşır. Gövdenin maliyeti N'den bağımsızlaşır.
- **Uzak alan** büyük N'de parça parça (chunked) hesaplanır.
- **Hibrit değer (garantili doğruluk):** tahmin edilen akım `solver.initial_guess` ile MLFMA'ya sıcak başlangıç
  verilir → sonuç MLFMA doğruluğunda, iterasyon sayısı azalır. Saf surrogate yeterince doğru olmasa bile kazanç vardır.

### 0.1 Başarı ölçütü (deney protokolü)
Bir parametrik çalışma (ör. M tasarım × A açı × F frekans) için **T = tümünün MLFMA ile çözüm süresi**.
1. Bütçenin bir oranı ρ (ör. %10–30) kadar simülasyon yapılır. İki kaldıraç vardır:
   - tasarımların bir kısmı (Sobol / aktif öğrenme),
   - her tasarımın açılarının/frekanslarının bir kısmı (MLFMA'da her açı ayrı çözüm olduğu için gerçek tasarruf).
2. Surrogate bu kısmi etiketlerle eğitilir (etiket maskesi); belirsizliğe göre (topluluk) bir sonraki tur seçilir
   (birim maliyet başına en yüksek belirsizlik). Birkaç tur.
3. Kalan her şey tahmin edilir. Doğruluk, ayrıca tam çözülmüş bir **test kümesiyle** ölçülür (bu kümenin maliyeti
   bütçeye sayılmaz; yalnız değerlendirme içindir).
4. Raporlanan: doğruluk (σ RMS dB / Austin ölçütü, sektör ortalaması hatası, Spearman) **bütçe oranına karşı** eğrisi ve
   hedef doğrulukta **hızlanma = T / (T_sim + T_eğitim + T_tahmin)**.

### 0.2 Üretim veri seti (onaylandı)
| | Değer |
|---|---|
| Geometri | 240 = 200 eğitim havuzu (Sobol) + 20 test (aralık içi) + 20 OOD (aralık dışı) — PRIME kapalı kanal morphing, 5 parametre |
| Frekans | 9: ölçek modeli 10.0–15.0 GHz, 0.625 GHz adım (tam ölçek ≈155–232 MHz); sabit ağ, 15 GHz'te λ/10 (2 mm; ort. kenar λ/14, maks. λ/8) → **N = 66 513** (onaylandı) |
| Uyarım | θ = 90°, φ 0–180° 1° adım × 2 polarizasyon = 362 / frekans; MLFMA + GMRES + SAI, tol 1e-3 |
| Kaynak | TRUBA, 160 eşzamanlı çekirdek; T ≈ 7.4k çekirdek-saat ≈ 2 gün (uçakta 3.5× küre iterasyonu varsayımı; TRUBA pilotunda düzeltilecek) |
| Depolama | σ ve F tüm uyarımlar; RWG katsayıları her 20. uyarımda, iki polarizasyon dönüşümlü (~22 GB, TRUBA'da); Colab için ≤ 15 GB'lık ince kopya |
| Eğitim alt kümeleri | geometri 25/50/100/200 × frekans 9/5 (tek indeksler)/3 × uyarım %100/50/25/10; görülmeyen frekanslar (çift indeksler) bant içi interpolasyon testi |

## 1. Kavite reposunda ne var, ne öğrendik

### 1.1 Mimari (docs/28)
```
CAD → eğri tet ağı → token: tet başına 14 kuadratür noktası, 9 özellik (x, y, z, duvara uzaklık, duvar yönü,
hacim ağırlığı, burulma fonksiyonu)
  → gövde: RFF(x) + MLP + 4 × kütle-farkında lineer dikkat bloğu (MassAwareBlock, ağırlık = kuadratür ağırlığı)
  → başlık: her noktada m = 24 vektör alanı ψ_j
  → SABİT doğrusal harita: V = C·P·ψ  (HCurl p2 serbestlik dereceleri, duvar = 0)
  → fiziksel çözüm katmanı: gradyan izdüşümü + Rayleigh–Ritz → frekans + alan
```
Ana fikir: **ağ fiziksel olarak serbest bir şey üretir, son adım sabit ve kesin bir fiziksel operatördür**.
Böylece fiziksel kısıtlar (PEC, min-max sınırı) yapı gereği sağlanır.

### 1.2 Pilot sonuçlarından dersler (docs/39)
| Bulgu | RKA'ya etkisi |
|---|---|
| Kütle normunda hata %8, **enerji normunda %25**: ağ alanın kaba şeklini öğreniyor, kenar/duvar yakınındaki **ince yapıyı** öğrenemiyor. Sebep: lineer dikkat düşük ranklı küresel bilgi taşıyor. | RKA'da kenar kırınımı, uç, kuyruk-gövde köşesi tam olarak "ince yapı". **İlk günden yerel katman** (ağ grafında mesaj geçirme) + çok ölçekli RFF. |
| Veri yolu darboğazı: FEM operatörleri her örnek için CPU'da yeniden kuruluyor, GPU %40 boşta. | Bizim fiziksel katmanımız (uzak alan integrali) **matrissiz ve GPU'da ucuz**; ön hesap yok. |
| Değer önerisi beklenenden zayıf (~3–5×), çünkü ağ üretimi + operatör kurulumu baskın. | Morphing ile ağ üretimi **milisaniye**; tam dalga çözüm dakikalar–saatler → gerçek kazanç 10³–10⁵×. Ölçülecek. |
| OOD ailelerde belirgin kötü. | Parametre uzayının dışında ayrı test seti; belirsizlik tahmini (topluluk) şart. |
| Yedek değer: model alt uzayı FE çözücüsüne sıcak başlangıç. | Tahmin edilen akım **GMRES başlangıç tahmini** olur → MLFMA iterasyonlarını düşürür. Model yeterince doğru olmasa bile hızlandırıcı. |

### 1.3 Doğrudan alınacak bileşenler
| Bileşen | Dosya | Kullanım |
|---|---|---|
| RFF, LinearAttention (kütle ağırlıklı), MassAwareBlock, mass_weights | `src/models/layers.py` | Gövdenin aynısı (ağırlık = üçgen alanı × kuadratür ağırlığı) |
| Gradyan kontrol noktası deseni | `eigenspace_operator_field.embed` | Büyük ağlarda bellek ÷2.5 |
| Lightning modülü iskeleti, ilerleme/kontrol noktası, adım profili | `src/training/*` | Eğitim altyapısı |
| YAML config + `--override` | `src/config.py`, `train.py` | Aynı kullanım |
| Çok sadakatli eğitim (LF/HF ağırlıkları) | docs/34, config | PO (LF) + tam dalga (HF) karışık veri |
| TRUBA SLURM betikleri, ajan iş akışı (AGENTS.md, docs/31 devir belgesi) | `cluster/truba/`, docs/32 | Büyük veri üretimi ve eğitim |
| Web arayüzündeki eğitim/veri seti sayfaları | `src/service/`, `web/` | İleride bizim arayüze "Eğitim" sekmesi |

Alınmayacaklar: H(curl) uzayları, Rayleigh–Ritz, Kp/CG, NGSolve/netgen bağımlılıkları (kaviteye özgü).
Kod **kopyalanıp** `surrogate/` altına alınır (kaynak commit not edilir); kavite reposuna bağımlılık eklenmez
(NGSolve vb. ağır bağımlılıklar gereksiz).

---

## 2. RKA operatörünün tasarımı

> **Rayleigh–Ritz yok.** Kavitede Ritz, kaynaksız bir **özdeğer** problemi (frekans + mod) olduğu için vardı. RKA
> kaynaklı bir **saçılma** problemi: gelen dalga bilinir, aranan yüzey akımıdır. Ağ akımı **doğrudan** tahmin eder;
> sonrasındaki tek adım RKA'nın tanımı olan uzak alan integralidir (akımların ağırlıklı toplamı — çözücü,
> iterasyon ya da özdeğer yok).
>
> **Akım temsili (karar):** RWG katsayıları — çözücünün bilinmeyenleri; token = RWG kenarı. Etiket doğrudan
> çözücüden gelir, uzak alan çözücüdeki aynı RWG kuadratür tablosuyla hesaplanır, tahmin GMRES'e sıcak başlangıç
> olarak verilebilir.

### 2.1 Neyi öğreniyoruz
Tasarım keşfinde istenen çıktı **σ_θθ, σ_φφ (φ, f)**. Ama σ'yı doğrudan tahmin etmek zordur: açıya ve frekansa göre
çok hızlı salınır (girişim lobları, derin sıfırlar). Bu yüzden **ağ yüzey akımını doğrudan tahmin eder, RKA akımdan
uzak alan integraliyle (RKA'nın tanımı) hesaplanır.** (σ'yı doğrudan tahmin eden model Faz 2'de referans olarak kalır.)

```
yüzey ağı → token: üçgen kuadratür noktaları (3–7/üçgen)
  özellikler: konum, normal n̂, eğrilik, yerel kenar boyu, en yakın keskin kenara uzaklık + dihedral açı,
              alan ağırlığı
  → gövde (geometri başına BİR kez): RFF (çok ölçekli) + MLP + [lineer dikkat ↔ yerel mesaj geçirme] blokları
  → uyarım başlığı (uyarım başına, hafif): FiLM(k̂ᵢ, ê, kL) ile koşullanmış MLP
       girdiler: gövde gömmesi h_q, n̂·k̂ᵢ (aydınlık/gölge), ê ve k̂ᵢ'nin yerel teğet bileşenleri
       çıktı: zarf akımı j̃(r_q) ∈ ℂ³ (teğet)
  → UZAK ALAN İNTEGRALİ (RKA'nın tanımı; öğrenilen parametre yok, türevlenebilir, GPU'da ucuz):
       J(r) = e^{−jk k̂ᵢ·r} · [ j̃_PO(r) + Δj̃(r) ]           (faz çıkarımı + PO artığı)
       F(r̂) = −(jkη₀/4π) (I − r̂r̂) Σ_q w_q J(r_q) e^{+jk r̂·r_q}   (CONVENTIONS.md uzak alanı)
       σ = 4π |F_p|²
```

Neden böyle:
- **Faz çıkarımı:** akımın hızlı salınan kısmı (gelen dalganın fazı) analitik olarak bilinir. Ağ yalnız yavaş
  değişen zarfı öğrenir; açıdaki hızlı salınımlar uzak alan integralinde **kesin** olarak oluşur.
- **PO artığı:** j̃_PO = 2 n̂ × H_inc (aydınlık tarafta), gölgede 0. Aynasal yansımaları zaten doğru verir. Ağ yalnız
  düzeltmeyi (kenar kırınımı, sürünen/ilerleyen dalga, çoklu yansıma) öğrenir. Bu, kaviteden aldığımız ders 1 ile
  uyumlu: düzeltmeler **yerel**, bu yüzden yerel katman şart.
- **Fiziksel tutarlılık:** σ her zaman geçerli bir akım dağılımından gelir; uyarımlar arası tutarlılık (karşılıklılık)
  ve frekans ölçeklemesi yapı gereği daha iyi korunur.
- **Ağdan bağımsızlık:** model ağı (modelin kullandığı ağ) çözücü ağından ayrıdır (kavitedeki "model mesh"/"label mesh"
  ayrımı). σ etiketi ağdan bağımsızdır; akım etiketleri model ağına izdüşürülür.

### 2.2 Kayıp fonksiyonu
| Terim | Açıklama |
|---|---|
| L_σ | dBsm'de σ hatası, taban = maks − 50 dB, lob bölgeleri ağırlıklı (Austin −80 dB eşik ölçütüne uyumlu). Tüm uyarımlarda. |
| L_F | karmaşık uzak alan F'nin bağıl hatası (faz bilgisi daha güçlü denetim verir) |
| L_J | akım zarfının bağıl L2 hatası — yalnız etiketinde akım saklanan uyarım alt kümesinde |
| L_sektör | tasarım hedefi: burun ±30° sektör ortalaması (dB) — sıralama doğruluğunu doğrudan iyileştirir |

### 2.3 Çok sadakatli veri (kavite docs/34 deseni)
- **LF:** PO (ms/tasarım) — sınırsız veri, ön eğitim.
- **HF:** MoM/MLFMA etiketleri — ince ayar ve doğrulama.
- Örnek başına sadakat bayrağı ve ağırlıkları (kavitedeki `fidelity_weights`).

---

## 3. Veri

### 3.1 Geometri ailesi (karar: PRIME morphing)
- Temel: Austin PRIME (kapalı kanal ile başla; açık kanal kavite fiziği nedeniyle ikinci aşama).
- 5 parametre (FFD/RBF morphing): kanat ok açısı, kanat açıklığı, dikey kuyruk yatıklığı, burun uzunluğu, gövde
  genişliği. Sabit ağ yapısı (aynı düğüm/üçgen bağlantısı) → akımlar tasarımlar arasında birebir karşılaştırılabilir.
- Geçerlilik kontrolleri: kendi kendini kesme, üçgen kalitesi, λ/10 koşulu (gerekirse Gmsh ile yeniden ağ).
- Örnekleme: Sobol; bölünme tasarım bazında 70/15/15 + aralık dışı (OOD) test seti.

### 3.2 Etiketler (rka_solve)
- Bant: ölçek modelinde 2.5–5 GHz (tam ölçekte VHF) → N ≈ 5–20 bin, yoğun MoM + LU (tüm açılar tek ayrıştırmayla).
- Uyarım: θ = 90°, φ 0–180° adım 1°, 2 polarizasyon; 5 frekans (pilotta ölçülüp gerekirse artırılır).
- Saklanacak: σ ve karmaşık F tüm uyarımlarda (küçük); **akımlar yalnız ~36 uyarımda** (tümü tasarım başına
  GB'larca olur).
- Biçim: geometri başına bir grup, H5 parçaları (kavite reposundaki parça düzeni): parametreler, model ağı, kuadratür
  verisi, özellikler, σ/F, akım alt kümesi, çözücü meta verisi (N, süre, rezidü).

### 3.3 Bütçe (kestirim, pilotta ölçülecek; 8 vCPU)
| İş | Süre |
|---|---|
| Pilot: 30 tasarım × 5 frekans | ~1–2 saat |
| Tam veri: 300 tasarım | ~10–20 saat (TRUBA'da paralel: saatler) |
| Eğitim (Colab GPU / TRUBA) | saatler |
| Tasarım keşfi, 5 000 değerlendirme: tam dalga | ~2–4 hafta |
| Aynı keşif: surrogate | dakikalar |

---

## 4. Fazlar ve kabul ölçütleri

| Faz | İş | Kabul ölçütü |
|---|---|---|
| **0. Altyapı** | `surrogate/` paketi: kavite reposundan gövde katmanları + eğitim iskeleti; PyTorch uzak alan operatörü (faz çıkarımlı); PO akımı; H5 veri seti şeması | Torch uzak alanı C++ `FarFieldEvaluator` ile 1e-6 uyumlu; PO plakada analitik formüle uyuyor; kopyalanan katmanların birim testleri geçiyor |
| **1. Geometri + veri** | PRIME morphing (5 parametre), geçerlilik kontrolleri, toplu veri üretim betiği (kaldığı yerden devam, paralel) | Morph'lanmış ağlar kapalı/manifold; pilot 30 tasarım çözüldü, süre ve bellek ölçüldü; temel PRIME sonucu Austin ölçümüyle ≲ 1 dB |
| **2. Referans modeller** | PO'nun tek başına hatası; GP / POD+GP (literatürdeki Taj et al. yöntemi); MLP | Her birinin test hatası raporlandı → operatör modelin geçmesi gereken çıta |
| **3. Operatör model** | Gövde + yerel katman + uyarım başlığı + fiziksel katman; kayıplar; çok sadakatli eğitim | Test: sektör ortalaması hatası ≤ 1 dB, örüntü hatası (Austin ölçütü) ≤ 2 dB, sıralama (Spearman) ≥ 0.9; referans modellerden daha iyi |
| **4. Değer** | Hız ölçümü (morph + tahmin vs çözücü); OOD testi; **sıcak başlangıç**: tahmin edilen akımla GMRES iterasyon azalması | Hızlanma ≥ 10³×; OOD bozulması raporlandı; sıcak başlangıç iterasyonu ölçülebilir şekilde düşürüyor |
| **5. Entegrasyon** | Backend'de "Surrogate tahmini" ucu, arayüzde anlık RKA + belirsizlik bandı; NSGA-II Pareto taraması; Pareto tasarımlarının çözücüyle doğrulanması | Uçtan uca demo; Pareto tasarımlarında surrogate–çözücü farkı ≤ 1 dB |

## 5. Riskler
- **Hızlı açısal salınım / derin sıfırlar:** faz çıkarımı + dB tabanı + lob ağırlıklı kayıp.
- **İnce yapı (kenarlar):** kavite pilotundaki enerji normu sorununun RKA karşılığı → yerel katmanlar, keskin kenar
  özellikleri, PO artığı.
- **Akım etiketi boyutu:** alt küme saklama; ana denetim σ/F üzerinden.
- **Çoklu yansıma / kavite (açık kanal):** PO artığı yetmeyebilir; ilk faz kapalı kanalla.
- **Morph aralığı:** büyük deformasyonda ağ kalitesi → yeniden ağ, sabit bağlantı varsayımı bozulur (model ağı
  ayrımı bunu tolere eder).
- **GPU:** eğitim için Colab GPU ya da TRUBA gerekir (bu makinede GPU yok).

## 6. İlk adım
Faz 0 ve Faz 1 paralel başlatılabilir:
1. `surrogate/` altyapısı + torch uzak alan/PO operatörü + testler.
2. PRIME morphing prototipi (bölge ayrımı, 5 parametre, uç değer görüntüleri, kalite raporu) + pilot veri üretimi.

## 7. İleride (kenarda bekleyen fikirler)

### 7.1 Fiziksel rezidü ile güven göstergesi (kararlaştırıldı, sonraya bırakıldı)
Tahmin edilen akım I için MoM denkleminin bağıl rezidüsü **r = ‖Z·I_tahmin − V‖ / ‖V‖**, referans çözüm olmadan,
**tek bir MLFMA matris-vektör çarpımıyla** hesaplanır (tam GMRES çözümünün ~1/40'ı). CFIE iyi koşullu olduğundan
rezidü akım hatasının güvenilir bir göstergesidir (kesin sınır için ‖Z⁻¹‖ kararlılık sabiti gerekir).
- Gereken: `rka_solve`'a "yalnız rezidü" modu (verilen katsayılar için ‖Zx − b‖/‖b‖, çözüm yok; `initial_guess`
  dosya biçimini kullanır).
- Kullanım: (a) referanssız güven skoru; (b) rezidü → σ hatası ilişkisinin conformal kalibrasyonu;
  (c) **"güven ya da çöz" kuralı**: rezidü/belirsizlik eşiği aşılırsa o tasarım, tahmin sıcak başlangıç verilerek
  MLFMA ile çözülür; (d) aktif öğrenmede seçim kriteri.
- İlgili literatür: a posteriori sertifikalı PINN hata sınırları (arXiv 2210.03426, 2502.20336), fizik rezidüsüyle
  kendini denetleyen surrogate'lar (arXiv 2607.10333).

### 7.2 Diğer UQ katmanları (değerlendirilecek)
- Deep ensemble (5 model) → göreli belirsizlik (Faz 3'te var).
- Split conformal kalibrasyon → kapsam garantili aralık (arXiv 2606.09923, 2608.28515).
- Eğitim kümesine gizil uzayda uzaklık → OOD uyarısı (SimAI'nin eski yöntemine benzer).
