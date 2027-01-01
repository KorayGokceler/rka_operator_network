# Ajan görev mesajları

> **İç belge, müşteriye verilmez.** [IS_PAKETLERI.md](IS_PAKETLERI.md) içindeki 70 paketin her biri için bir ajana
> gönderilmeye hazır mesaj. Sıra, sürüm ve karar noktaları o belgededir; burada yalnız işin nasıl yapılacağı yazar.

## Nasıl kullanılır?

- **Tek satırla:** yeni bir oturuma "`docs/AJAN_GOREVLERI.md` içindeki A1 görevini yap" yazmak yeterlidir.
- **Kopyalayarak:** görevin altındaki kutuyu olduğu gibi gönderin.
- **Sahibin paketleri (I3, J2 gibi):** ajan metni, listeyi ya da karşılaştırmayı hazırlar; imza, gönderme, satın alma ve
  karar sahibindir.

### Aynı anda verilmemesi gerekenler

Bu gruplardaki görevler aynı dosyaları değiştirir. Bir gruptan aynı anda yalnız **bir** görev çalışsın.

| Grup | Görevler | Ortak yer |
|---|---|---|
| Model | A1, A2, A3, A6, A8 | `surrogate/rka_surrogate/model.py`, `backbones.py`, `train.py` |
| Güven | B2, B3, B4, C2 | `backend/app/demo.py`, Tasarım sayfası |
| Optimizasyon | C1-C8 | `backend/app/optimize.py`, `genetic.py` |
| Aileler ve veri | C3, D3, D5, G8 | `python/rka_py/geometry/families.py`, `python/rka_py/datagen/` |
| Çözücü | E1, E3, E4, E5, E6, E8 | `core/`, `apps/rka_solve/` |
| Hedefler | F1, F3, F5, F6 | `backend/app/targets/`, `jobs.py`, `training.py` |
| Kurulum | I1, I2, I4, I5, I6 | `desktop/` |

## Ortak kurallar

Her görev mesajı bu bölüme dayanır. Ajan önce bunu okur.

**Başlamadan**

1. `docs/IS_PAKETLERI.md` içinde görevinin satırını oku: ölçüt, "Önce" sütunu, sürüm. Önceki paket bitmemişse başlama,
   neyin eksik olduğunu söyle.
2. Sözleşmeler bağlayıcıdır: `docs/CONVENTIONS.md` (işaret, açı, polarizasyon) ve `docs/contracts/`.
3. `docs/arsiv/` içinde aynı konuda ölçüm var mı bak. Denenmiş ve kaybetmiş bir yolu gerekçesiz tekrarlama. Silinmiş
   araçlar `arsiv` dalındadır (`git show origin/arsiv:<yol>`).

**Çalışırken**

4. Tek başına çalış, alt ajan başlatma. Kapsamı büyütme; bulduğun başka sorunları rapora yaz.
5. Küçük ve geri alınabilir kararları kendin ver ve rapora yaz. Yalnız şunları sahibine sor: para harcama, dosya ya da dal
   silme, dışarıya ileti, ürün yönü, çözücünün sayısal sonucunu değiştiren karar.
6. Yeni davranış testle gelir. Arayüz metni Türkçe ve İngilizce yazılır (`frontend/src/i18n/tr.ts`, `en.ts`). Arayüz
   ya da dosya biçimi değişirse sözleşme, okuyan ve yazan kod birlikte değişir.
7. Eski dosyalar ve eski modeller açılmaya devam eder. Yeni model seçeneğinin varsayılanı eski davranıştır.
8. Lisansı uygun olmayan koddan satır alma (`docs/research/MIMARI_LISANSLARI.md`). `arch: abupt` yalnız tanıtım
   içindir; satılacak modele temel olmaz.
9. Anahtar, token, parola, kişisel bilgi ve müşteri geometrisi depoya, kayda ya da komut çıktısına yazılmaz. Sahibinden
   bunları sohbete yapıştırması istenmez.
10. Yalnız genel ve parametrik geometri kullan. Silah sistemi, gerçek bir platformun gizli ayrıntısı ve hedef
    tespitinden kaçınma amaçlı iş bu planın dışındadır; öyle bir istek gelirse dur ve sahibine bildir.

**Ölçerken**

11. Ölçmediğin sayıyı ölçülmüş gibi yazma. Her sayının yanında veri, ayar, tohum sayısı ve donanım bulunsun.
12. Model seçimi yalnız `val` ile yapılır; `test` ve `ood` sonda bir kez açılır. Tohumlar arası farktan küçük kazanç,
    kazanç sayılmaz.
13. Uzun koşudan önce küçük deneme yap. Büyük işi başlatmadan süre, bellek ve ücret tahmini ver.

**Testler**

```bash
export PYTHONPATH=$PWD:$PWD/python:$PWD/surrogate
cmake --preset release && cmake --build --preset release     # C++ değiştiyse ya da çözücü gerekiyorsa
python3 tools/run_tests.py surrogate                         # backend, python, frontend, integration, desktop, rka, release
python3 tools/release/check_docs.py && python3 tools/release/check_trace.py --check
```

`RKA_SOLVER_PATH` derlenen `rka_solve` dosyasını göstermezse gerçek çözücü testleri atlanır. **Atlanan test geçmiş
sayılmaz.** Testi kapatarak ya da sınırını gevşeterek yeşil yapma.

**Bitirirken**

14. Ölçüt tutmadıysa bir kez daha farklı bir yol dene; yine tutmazsa dur, "tutmadı" yaz ve nedenini açıkla. Olumsuz sonuç
    da sonuçtur.
15. Dosyaları adıyla ekleyip kaydet (`git add -A` yok). Pull request'i yalnız sahibi isterse aç. Oturumuna verilen dal
    kuralları geçerlidir.
16. `docs/IS_PAKETLERI.md` sonundaki tabloya tarih, sonuç ve commit satırını ekle. Davranış değiştiyse `CHANGELOG.md`,
    gereksinim karşılandıysa `docs/muhendislik/requirements.csv` güncellenir.
17. Rapor sahibine Türkçe ve kısa yazılır: **ne değişti, sayılarla sonuç, ne denenmedi, sahibinden ne gerekiyor.**
    Uygunluk ya da belge iddiası yazma; müşteriye gidebilecek metinde yöntem ayrıntısı verme.

---

## A. Vekil model

### A1 · Doğrusal uyarım başlığı

```text
GÖREV A1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Geometri ve frekans sabitken yüzey akımı gelen alana karmaşık doğrusal bağlıdır. Bugünkü başlık (ExcitationHead,
surrogate/rka_surrogate/model.py) bunu bilmiyor: açı ve polarizasyonu FiLM ve MLP ile, her noktada ayrı ve doğrusal
olmayan biçimde işliyor. Bu yapıyı kurala uygun ikinci bir başlıkla tamamla.

OKU: model.py (RcsOperator.encode, _head_currents, _incidence), physics.py (gelen alan, PO, faz), backbones.py,
surrogate/README.md. Fikir kaynağı: arXiv 2612.38170 (kodu yok, yöntemi kendin yaz).

YAP:
1. model.head: film (varsayılan, bugünkü) | linear seçeneğini ekle.
2. linear: gövdenin ürettiği h (B,T,D) yalnız KATSAYI üretir. Gelen alan her token'da 6 karmaşık bileşenle girer: teğet
   E_t ve n×H (faz dahil). Karmaşık kaldırma matrisi D_i(h), birkaç blok, karmaşık çıkış matrisi O_i(h). Dalga kolunda
   bias, aktivasyon ve norm YOK.
3. Blok: düşük ranklı küresel yayılım (ağırlıkları h'den, token alanıyla ağırlıklı), ardından komşu farkı düzeltmesi
   (ağırlıkları k·mesafe, yön ve normallerden).
4. PO: bugünkü PO başlangıcı aydınlık/gölge ayrımını açıya göre yapar, bu yüzden açılar arasında doğrusal değildir. İki
   yolu da kur ve ölç: (a) PO + doğrusal düzeltme, (b) tamamen doğrusal. Hangisinin neyi koruduğunu belgele.
5. Gelen faz dışarı alınırsa farklı açıların toplamı bozulmamalı: doğrusallığı fazı geri koyulmuş akımda sına.
6. Seçeneği backend/app/train_config.py anahtar listesine ve sweep dosyasına ekle.

SINIR: film sonuçları bit düzeyinde değişmesin. arch: abupt'a dokunma.

KANIT: (b) yolunda toplama, karmaşık ölçekleme ve sıfır girdi testleri float64'te 1e-10 göreli hatanın altında. Küçük
veride (arsiv dalındaki python/rka_py/datagen/minibench.py ile üretilir) film ile aynı parametre ve adım bütçesinde, 3
tohumla akım ve RCS hatası; ayrıca tasarım başına 5, 10 ve 20 açıyla eğitim. Kazanç en çok az açıda beklenir.

TESLİM: kod, testler, karşılaştırma tablosu, "A2'ye hangi başlıkla girilmeli" önerisi.
```

### A2 · Gövde seçimi

```text
GÖREV A2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A1.

AMAÇ: Satılacak modelin gövdesini seçmek: model.backbone galerkin | transolver | anchor.

OKU: surrogate/rka_surrogate/backbones.py, sweep.py, surrogate/configs/sweeps/arch_v1.yaml,
docs/arsiv/SURROGATE_RESEARCH.md, docs/arsiv/gpu-efficiency.md, docs/research/MIMARI_LISANSLARI.md. Arşivdeki küçük veri
ölçümünde daha uzun
eğitim, mimari değişikliklerinin hepsini geçmişti; bu yüzden her aday aynı adım sayısında VE yakınsayana dek karşılaştırılır.

YAP:
1. anchor için: kodun kaynağını dosya başlıkları ve git geçmişinden çıkar. AB-UPT deposundan uyarlanmış satır var mı, yoksa
   makaledeki fikirden mi yazılmış? Bulguyu yaz, hukuki sonuç çıkarma. Şüphe varsa aday listesinden çıkar.
2. Yeni sweep: gövde x başlık (A1'in kazananı ve film), eşit parametre (±%10), 3 tohum.
3. Ölç: val akım hatası, RCS RMS dB, tasarım sıralaması (Spearman), adım süresi, tepe bellek.
4. Token sayısını 2 değerde dene; sonuç token sayısına göre değişiyor mu?

SINIR: test ve ood bölümleri yalnız seçilen tek aday için bir kez açılır.

KANIT: ortalama ve tohum yayılımıyla tablo; fark yayılımdan küçükse "berabere" yaz ve daha ucuz olanı öner.

TESLİM: sweep dosyası, tablo, bir paragraf öneri. A3'e gidilip gidilmeyeceğini sahibine sor.
```

### A3 · 1 milyon bilinmeyen için ayar

```text
GÖREV A3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A2, F2.

AMAÇ: Seçilen mimariyi İHA setinde (uav2: 34 parametre, 192 eğitim / 32 val / 32 test tasarımı, ortalama N 1,07 milyon,
yalnız 9,65 GHz, tasarım başına 20 açı x 2 polarizasyon) tek bir kiralık GPU'da eğitilebilir hale getirmek.

OKU: surrogate/configs/gpu24_1m.yaml, sweeps/uav_1m.yaml (abupt içindir, yalnız veri ayarlarını örnek al),
surrogate/rka_surrogate/data.py (data.compact ve önbellek), gpu_cost.py, tools/gpu_profile.py,
docs/arsiv/gpu-efficiency.md.

YAP:
1. Yeni ayar dosyası: surrogate/configs/sweeps/uav_rcs.yaml, arch: rcs. Arayüze ön ayar olarak ekle.
2. Token bütçesini yüzey alanı/λ² ile hesaplayan seçenek; λ² başına en az 4 token'dan başla ve gerekçesini ölç.
3. Gerçek dosya yokken tools/synthetic.py ile aynı boyda sahte tasarım üret; bellek, veri yükleme ve kayıp yolunu onda sına.
4. Sahibin GPU'sunda çalışacak tek komutluk kısa deneme betiği: 200 adım, tepe bellek, adım süresi, veri yükleme payı.
   Çıktıyı tek bir JSON ve 10 satırlık özete yaz.

SINIR: tam eğitimi başlatma. Betik kiralık makinede veri ya da anahtar bırakmasın.

KANIT: sahibin gönderdiği özetten: bellek sınırın altında, kayıp düşüyor, GPU'nun veri bekleme payı %20'nin altında. Tam
eğitimin saat ve ücret aralığı hesaplanmış.

TESLİM: ayar, betik, adım adım komutlar, ücret tahmini ve harcama onayı sorusu.
```

### A4 · İlk satılabilir model

```text
GÖREV A4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A3, D1, D2. Harcama onayı yazılı olmalı.

AMAÇ: İHA setinde satılabilir ilk modeli eğitmek ve doğruluğunu test tasarımlarında ölçmek.

OKU: A3 ayarı, D1 denetim raporu, surrogate/rka_surrogate/train.py, evaluate.py, card.py, current_metrics.py.

YAP:
1. Eğitimden ÖNCE kabul sınırlarını yaz ve sahibine onaylat: akım göreli hatası, RCS RMS dB, tasarım sıralaması. Sınırı
   sonuca göre sonradan değiştirme.
2. Komutları hazırla: kopyala, başlat, kesilirse sürdür, sonucu geri al, makineyi kapat. Ara kayıt kaybolmasın.
3. Eğitim sürerken izlenecek 3 işaret ve "durdur" ölçütü ver (ör. val hatası belli sayıda ölçümde iyileşmiyorsa).
4. Bitince: 32 test tasarımında tam tarama, model kartı (card.py), en kötü 5 tasarımın incelemesi, basit tabanla
   (baselines.py ve PO) karşılaştırma.

SINIR: model yalnız 9,65 GHz'de geçerlidir; kart ve arayüz bunu açıkça yazsın. Test sonuçlarına bakıp aynı testle yeniden
ayar yapma.

KANIT: model kartı, sınırlarla karşılaştırma tablosu. Sınır tutmazsa IS_PAKETLERI.md bölüm 5'teki "Hayır" yolunu öner.

TESLİM: kart, özet, model dosyasının özeti (SHA-256) ve saklandığı yer, harcanan saat ve ücret.
```

### A5 · İsteğe bağlı polarizasyon

```text
GÖREV A5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: 45°, sağ/sol dairesel ve kullanıcının yazdığı polarizasyonda RCS. Yeni çözüm ya da eğitim gerekmez: alanlar
doğrusaldır, θ ve φ uyarımlarının karmaşık uzak alanları toplanır.

OKU: docs/CONVENTIONS.md (σ_pq: p alıcı, q verici), docs/contracts/result_hdf5.md (/rcs/far_field_*),
backend/app/routers/results.py, routers/demo.py, frontend/src/pages/results/RcsTab.tsx.

YAP:
1. Saf bir fonksiyon: 2x2 saçılma matrisi ile verici ve alıcı Jones vektöründen σ. Dairesel polarizasyonda geri saçılma
   yönündeki dönüş tanımını (alıcı tabanı) açıkça yaz; sık yapılan hata budur.
2. Sonuçlar ekranına seçim: θ, φ, 45°, 135°, sağ dairesel, sol dairesel. Model tahmininde de aynı yol.
3. İki polarizasyondan biri çözülmemişse seçenek kapalı olsun ve nedeni yazsın.

SINIR: dB değerleri değil, karmaşık alanlar toplanır. Kayıtlı dosya biçimi değişmez.

KANIT: kürede geri saçılmada aynı yönlü dairesel bileşen sıfıra, ters yönlü bileşen doğrusal eş polarizasyona eşit
(analitik); levhada çözücünün θ ve φ sonuçlarıyla elle hesap uyumlu; arayüz testi.

TESLİM: kod, test, kılavuza kısa bölüm.
```

### A6 · Frekans genellemesi

```text
GÖREV A6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4, D4.

AMAÇ: Modelin eğitimde görmediği ara frekanslarda güvenilir olması.

OKU: docs/arsiv/freq-hybrid.md, layers.py FrequencyEmbedding (frekans ağa yalnız kL ile girer), sweep seçeneği
model.freq_terms, D4 kapsam raporu.

YAP:
1. Taban: aynı tasarımın iki komşu frekansında, gelen faz çıkarılmış akımların ortalaması. Model bunu geçmiyorsa frekans
   genellemesi yok demektir.
2. Her üçüncü eğitim frekansını dışarıda bırakan deney kur. Adımı Δf = c/(2D)'nin 1, 1/2 ve 1/4 katında dene (D: cismin
   en uzun boyu).
3. Değişkenler: freq_terms, eğitimde frekansı hafifçe oynatma, token'lar arası mesafeyi k·r ile veren çekirdek.
4. Rezonansa yakın frekansları ayrıca işaretle; ortalama hatayı onlar belirleyebilir.

SINIR: eğitim bandının dışına tahmin vaadi yok; uygulama bugünkü gibi reddeder.

KANIT: görülmemiş ara frekansta model ve taban hatası, 3 tohum; cismin boyuna göre gereken frekans adımı için bir kural.

TESLİM: tablo, kural, ayar önerisi, D4 için yeterli en az frekans sayısı.
```

### A7 · Aileler arası genelleme

```text
GÖREV A7. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4, D5.

AMAÇ: Yeni bir tasarım ailesinde modeli sıfırdan eğitmek yerine az sayıda tasarımla ince ayar yapmak.

OKU: surrogate/README.md (ağa tasarım parametresi girmez, yalnız geometri girer; bu aileler arası geçişi mümkün kılar),
data.py'nin birden çok aileyi aynı eğitimde okuma yolu, D5 denetim raporları.

YAP:
1. Çok aileli eğitim: aile başına dengeli örnekleme ve aile bazında ayrı val hatası.
2. İnce ayar modu: hazır modelden başla, yalnız başlık ya da bütün ağ. Model kartına üst modelin özeti (SHA-256) girsin.
3. Öğrenme eğrisi: yeni ailede 5, 10, 20, 40, 80 tasarımla sıfırdan ve ince ayarla.
4. Yeni aile eğitim ailelerinden ne kadar uzak? Ağdan bağımsız geometri istatistikleriyle (kL, eğrilik dağılımı) bir uzaklık
   ver ve kazançla ilişkisine bak.

SINIR: aynı tasarımın iki bölüme düşmediğini splits.py ile denetle. Ailelerin veri hakları uyuşmuyorsa birleştirme.

KANIT: aynı hata için gereken tasarım sayısı, sıfırdan ve ince ayarla; 3 tohum.

TESLİM: eğri, "yeni müşteri için kaç çözüm gerekir" tahmini, arayüzde ince ayar seçeneği için öneri.
```

### A8 · Türevli tahmin

```text
GÖREV A8. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4.

AMAÇ: RCS hedefinin tasarım parametrelerine göre türevini modelden almak (C8 bunu kullanacak).

OKU: docs/arsiv/OPTIMIZATION_PLAN.md bölüm 2-3, python/rka_py/geometry/morph.py ve uav.py, features.py, interp.py,
farfield.py (uzak alan zaten türevlenebilir).

YAP:
1. Önce sabit ağlı aile: parametre → köşeler → öznitelik → ağ → akım → uzak alan → hedef. Köşe türevi analitik ya da
   merkezi farkla; gerisi torch.
2. Ayrık seçimler (token, komşuluk, keskin kenar bayrağı) türev adımında sabit tutulur. Bunun hatasını ölç.
3. Her tasarımda yeniden ağlanan aile (uav) için köşe türevi yoktur: ortak referans ağını taşıma ya da sonlu fark
   seçeneklerini karşılaştır, birini öner.
4. Çıkarım yolunu bozmadan ayrı bir giriş noktası yaz.

SINIR: normal tahmin yavaşlamasın, sonuçları değişmesin.

KANIT: merkezi farkla karşılaştırma, adım boyu taramasıyla; 10 tasarımda türev yönünün çözücünün gördüğü değişimle aynı
işarette olma oranı. Modelin türevi doğru ama çözücünün türevinden farklı olabilir; ikisini ayrı raporla.

TESLİM: fonksiyon, testler, hangi ailelerde kullanılabileceği.
```

## B. Tahmine güven

### B1 · RCS düzeltmesi

```text
GÖREV B1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Modelin yaklaşık akımıyla, tek bir operatör çarpımı kullanarak daha doğru RCS. Hata beklentisi: akım hatasının
ilk değil ikinci mertebesi.

YÖNTEM: EFIE Galerkin matrisi Z simetriktir (eşleniksiz devrik). Verici yönü a, alıcı yönü b, V uyarım, x yaklaşık akım:
  S_ba ≈ V_b^T x_a + x_b^T (V_a − Z x_a),   hata = (I_b − x_b)^T Z (I_a − x_a).
Monostatikte b = a; çapraz polarizasyonda b diğer polarizasyondur.

OKU: docs/contracts/solver_cli.md "Operator outputs" (apply_operator, save_rhs, solver.type none hazır), arsiv dalındaki
subspace_hybrid.py ve refine_bench.py, docs/arsiv/physics-refine.md (sonuç bölümü boş kalmış, sayı arama).

YAP:
1. Küçük kürede yoğun Z ile formülü ve S'den F'ye katsayıyı doğrula: kesin akımda düzeltme sıfır olmalı.
2. Kesin akıma %1-30 yapay hata ekle; düzeltmesiz ve düzeltmeli RCS hatasının eğimini çiz (1 ve 2 beklenir). Hem rastgele
   hem modelin gerçek hata biçiminde gürültü kullan.
3. Küçük veride eğitilmiş modelle ölç. Kıyas: aynı maliyetle 1, 3 ve 5 GMRES adımı.
4. Etiketler CFIE ile üretildi, düzeltme EFIE ister: ayrıklaştırma farkının koyduğu tabanı ayrıca ölç.

SINIR: kapalı cisimde iç rezonansa yakın frekansta EFIE zayıftır; en az bir örnek göster. Çözücüyü değiştirme.

KANIT: hata ve ek süre tablosu, en az 3 tasarım x 2 frekans. GMRES adımları daha iyiyse işi "kazanç yok" diye kapat.

TESLİM: küçük araç, testler, tablo, ürüne alınsın mı önerisi.
```

### B2 · Karşılıklılık göstergesi

```text
GÖREV B2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Çözücü çalıştırmadan tahminin güvenilirliği hakkında bir işaret. Fizik: S_pq(a→b) = S_qp(b→a). Model bunu bilerek
sağlamaz, bu yüzden fark hatayı ele verebilir.

OKU: surrogate/rka_surrogate/farfield.py (radiation_vector, far_field), inference.py, docs/CONVENTIONS.md (işaretler).

YAP:
1. Gösterge: her seçili yön için birkaç uzak ikinci yön seç, iki akımdan karşılıklı uzak alanları hesapla, göreli farkı
   ver. İşaret tanımını çözücünün bistatik sonuçlarında doğrula (fark çözücü toleransı düzeyinde olmalı).
2. Küçük veride eğitilmiş modelin val ve ood tasarımlarında gösterge ile gerçek akım ve RCS hatasının sıra uyumu
   (Spearman), tasarım bazında ve açı bazında.
3. Basit rakiple karşılaştır: eğitim tasarımlarına parametre uzaklığı.

SINIR: küçük fark doğruluk kanıtı değildir; model iki yönde aynı hatayı yapabilir. Metinde bunu söyle.

KANIT: sıra uyumu ve güven aralığı. 0,5'in altındaysa ya da parametre uzaklığından iyi değilse arayüze konmaz; B3'e girdi
olarak işe yarayıp yaramadığını yine de dene.

TESLİM: fonksiyon, test, tablo, karar önerisi.
```

### B3 · Güven aralığı

```text
GÖREV B3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4 (kod birleştirme ondan önce de yapılabilir).

AMAÇ: Her tahminin yanında, ölçülmüş bir hata aralığı.

OKU: claude/optimistic-allen-f3dj2s dalı (arsiv geçmişinde de vardır): docs/research/confidence.md,
surrogate/rka_surrogate/confidence.py, backend/app/demo.py değişiklikleri, ConfidenceSection.tsx. Yöntem: tasarım bazında
gruplanmış conformal kalibrasyon. Bugüne dek yalnız sentetik hatalarla sınandı.

YAP:
1. Dalı körlemesine birleştirme: ana dal o günden beri yeniden adlandırıldı (DemoPage yerine DesignPage). Değişikliği
   dosya dosya taşı, testlerini geçir.
2. Yeni ağlanan aileye (backend/app/demo_uav.py) de bağla.
3. arch: rcs modellerinde yayılım kaynağı yok: küçük topluluk (3 üye) ile yalnız uzaklık girdisini karşılaştır.
4. A4 modelini val tasarımlarıyla kalibre et, test ile kapsama ölç. Val, model seçiminde de kullanıldıysa bunun etkisini yaz.
5. Arayüzde tek cümle ve bant: "RCS hatası büyük olasılıkla ± x dB".

SINIR: %90 düzeyi için en az 9 kalibrasyon tasarımı gerekir; azsa düzeyi düşür ya da gösterme.

KANIT: 32 test tasarımında %80 ve %90 bantların gerçek kapsaması ve ortalama genişliği. 32 tasarımda ölçümün kendi
belirsizliğini de yaz.

TESLİM: kod, testler, kapsama tablosu, kılavuz bölümü.
```

### B4 · Modelden çözücüye geçiş

```text
GÖREV B4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: B3.

AMAÇ: Model emin değilse kullanıcı tek tıkla gerçek çözümü alsın ve ikisini yan yana görsün.

OKU: docs/arsiv/hybrid-warmstart.md. Ölçülmüş sonuç: %30 akım hatalı başlangıç tahmini yinelemeyi yalnız ~%11 azaltıyor;
yarıya indirmek için ~%3 hata gerekiyor. Yani asıl değer hızlanma değil, doğru zamanda doğru araca geçiş.
Kod: surrogate/rka_surrogate/export_guess.py, backend/app/optimize.py (design_mesh, doğrulama işleri), jobs.py.

YAP:
1. Tasarım sayfasında güven bandı seçilen sınırdan genişse öneri göster: yalnız en belirsiz açılar ya da tüm tarama, tahmini
   süre ve bellekle.
2. Çözüm bitince aynı grafikte model, bant ve çözücü; farkın banda girip girmediği.
3. Başlangıç tahminini isteğe bağlı bağla (solver.initial_guess); sunucu yolu API'ye açılmasın.
4. Çözücü sonucu, izin verilirse D6 siciline "yeni eğitim örneği adayı" olarak yazılsın.

SINIR: kullanıcı onaylamadan çözüm başlama.

KANIT: baştan sona test (gerçek çözücüyle küçük cisim); A4 modeliyle yineleme sayısı, soğuk başlangıç ve çözücünün kendi
"önceki açı" başlangıcıyla karşılaştırılmış.

TESLİM: akış, test, ölçülen kazanç. Kazanç %10'un altındaysa 3. maddeyi varsayılan kapalı bırak.
```

### B5 · Etkin öğrenme

```text
GÖREV B5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: B3.

AMAÇ: Çözülecek bir sonraki tasarımları, modele en çok katkı verecek biçimde seçmek.

OKU: surrogate/rka_surrogate/acquire.py (topluluk yayılımı / maliyet sıralaması hazır),
docs/contracts/surrogate_dataset.md "Rounds and merging", python/rka_py/datagen/cli.py (run --selection, --round).

YAP:
1. Benzetim: tam etiketli küçük veriyi havuz gibi kullan; modelin görmediği etiketler "çözüldükçe" açılır.
2. Seçim yöntemleri: rastgele, uzay doldurma (Sobol), topluluk yayılımı, yayılım + çeşitlilik. Aynı başlangıç kümesi.
3. Maliyeti tasarım sayısıyla değil çözüm saniyesiyle ölç; kurulum süresi açı başına süreden ayrıdır.
4. Açı seçimini ayrıca dene: aynı tasarımda gelen alanların QR sıralamasıyla seçilen açılar, rastgele açılara karşı.
5. Kazanan yöntemi uygulamaya "sıradaki tasarımları öner" olarak bağla; çıktı selection.json.

SINIR: seçim val/test etiketlerini göremez.

KANIT: hata - harcanan saniye eğrisi, en az 5 tohum. Kazanç rastgele seçimin yayılımından büyük olmalı.

TESLİM: eğriler, öneri, uav2 için "sonraki 32 tasarım" listesi (çözdürme kararı sahibinde).
```

## C. Tasarım ve optimizasyon

### C1 · Gerçek kazanç raporu

```text
GÖREV C1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4.

AMAÇ: Genetik algoritmanın bulduğu iyileşmenin ne kadarı çözücüde de var? Ürünün en önemli inandırıcılık sorusu budur.

OKU: backend/app/optimize.py (verify, verdict, distinct, Coverage), genetic.py, routers/optimize.py,
frontend/src/pages/OptimizePage.tsx.

YAP:
1. Deney tanımını önceden yaz: genel İHA ailesi, hedef (bir açı aralığında RCS ortalaması), değişkenler, hacim kısıtı,
   tohumlar, doğrulanacak aday sayısı. Sonuç görülünce değişmez.
2. En az 3 arama; her birinden başlangıç tasarımı, en iyi adaylar ve aynı bütçeyle rastgele aramanın en iyisi.
3. Hepsi aynı ağ kuralıyla çözülür; 2 adayda daha sık ağla tekrar.
4. Ölçüler: tahmin edilen ve gerçek iyileşme (dB), oranı, aday sıralamasının korunması, modelin iyimserliği.
5. Bu raporu uygulamanın kendisi üretsin: Optimizasyon sayfasında "Rapor" düğmesi.

SINIR: çözümler ~1 milyon bilinmeyenlidir; sahibin makinesi ya da kümesi gerekir. Önce sayı, süre ve maliyet listesi ver.

KANIT: en az 10 farklı adaylı tablo ve tahmin-gerçek grafiği.

TESLİM: rapor, tek cümlelik sonuç ("gösterilen iyileşmenin %X'i gerçek"), C2 için bulgular.
```

### C2 · Güvene göre arama

```text
GÖREV C2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: B3, C1.

AMAÇ: Aramanın, modelin yanıldığı yere kaçmasını azaltmak.

OKU: optimize.py (Evaluator, Coverage, max_coverage), B3 çıktısı, C1 raporu.

YAP:
1. Hedefe belirsizlik payı: skor = tahmin + κ·(bant genişliği), κ kullanıcıya "temkinli / dengeli / atak" olarak sunulur.
2. Bandı geniş olan ya da kapsam dışı işaretlenen adaylara kısıt ihlali gibi davran.
3. Parametre payı: adayın çevresinde küçük sapmalarla (üretim toleransı gibi) hedefin en kötü değeri; isteğe bağlı.
4. Hız: bant hesabı değerlendirme başına süreyi en çok iki katına çıkarsın.

SINIR: κ'yı C1'in doğrulanmış adaylarına bakarak ayarlama; yeni tohumlarla ve yeni çözümlerle sına.

KANIT: C1 deneyinin aynısı, eski ve yeni aramayla: doğrulanan iyileşme, gerçek/tahmin oranı, adayların çeşitliliği.
κ = 0 eski sonucu birebir verir (test).

TESLİM: kod, arayüz seçeneği, karşılaştırma tablosu, varsayılan önerisi.
```

### C3 · Kullanıcının kendi ailesi

```text
GÖREV C3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: D3.

AMAÇ: Tasarım ve Optimizasyon sayfaları ürünle gelen uçak, gemi ve İHA aileleri dışında da çalışsın (BS-08).

OKU: python/rka_py/geometry/families.py (kind_of, params_of, make_morph), backend/app/demo.py (Family, recover_base),
demo_uav.py, uav_worker.py, optimize.py design_mesh.

YAP:
1. Önce tek sayfalık tasarım notu: "aile" nedir? Ortak arayüz: parametre tanımları, geçerlilik, ağ(parametre), yeniden
   ağlanır mı. Mevcut üç aileyi bu arayüze taşı; davranış değişmesin.
2. Yeni aile kaynakları, kolaydan zora: (a) yalnız veri setindeki tasarımlar arasında gezinme; (b) ortak ağ topolojisi
   varsa köşe enterpolasyonu (parametre uzayında, kapsam denetimiyle); (c) kullanıcının komut satırı programı:
   parametre JSON → STL/STEP.
3. (c) yalnız sunucu ayar dosyasından tanımlanır, API ile komut verilemez; süre ve bellek sınırı uygulanır.
4. Kılavuza "Kendi aileniz" bölümü.

SINIR: üç hazır ailenin sayıları bit düzeyinde aynı kalsın.

KANIT: ürünle gelmeyen basit bir aile (ör. parametrik koni-silindir) için veri → model → optimizasyon → doğrulama zinciri
otomatik testte.

TESLİM: kod, örnek aile, kılavuz.
```

### C4 · Birden çok yükseliş açısı

```text
GÖREV C4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Optimizasyon ve çözücü doğrulaması yalnız tek yükseliş açılı setlerde çalışıyor (BS-09). Kısıtı kaldır.

OKU: backend/app/optimize.py (OptimizeRequest: yalnız phi_from/to; verify; solver_value), demo.py exc_angles,
docs/contracts/rest_api.md, docs/CONVENTIONS.md (yükseliş = 90° − θ).

YAP:
1. İsteğe yükseliş aralığı ekle; eski istekler aynı anlama gelsin.
2. İstatistik (ortalama, p90, en büyük) iki boyutlu açı kümesinde: katı açı ağırlığı (sin θ) seçeneği ve varsayılanın
   gerekçesi.
3. Doğrulama işi aynı açı kümesini çözsün; açı sırası sözleşmedeki gibi (θ hızlı değişir).
4. Modelin eğitildiği yükselişlerin dışı, bugünkü kapsam denetimi gibi reddedilsin.
5. Açı sayısı büyürse süre ve çözüm maliyeti başlamadan gösterilsin.

SINIR: eldeki setler θ = 90° ya da 85° içindir; yeni yetenek gerçek modelle değil, küçük sentetik sette sınanabilir. Bunu
yaz.

KANIT: iki yükselişli küçük sette arama ve doğrulama baştan sona; tek yükselişli eski koşu aynı sonucu verir.

TESLİM: kod, testler, sözleşme ve kılavuz güncellemesi, BS-09'un kapatılması.
```

### C5 · Çok hedefli arama

```text
GÖREV C5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: C2.

AMAÇ: Tek "en iyi" yerine ödünleşim eğrisi: RCS ile hacim, yüzey alanı ya da başka bir ölçü.

OKU: genetic.py (ask/tell arayüzü, kısıt ihlali), optimize.py, docs/arsiv/OPTIMIZATION_PLAN.md bölüm 1.

YAP:
1. NSGA-II: baskınlık sıralaması, kalabalık uzaklığı, kısıt önceliği. Yalnız NumPy. Kendi kodumuzla, makaleden.
2. Hedefler: RCS istatistiği (birden çok sektör ya da bant ayrı hedef olabilir), hacim, yüzey alanı, kullanıcının CSV ile
   verdiği ölçü.
3. Arayüz: eğri grafiği, noktaya tıklayınca tasarım, eğriden çeşitli adayları doğrulamaya gönderme.
4. C2'nin güven cezası her RCS hedefinde geçerli.

SINIR: 2-3 hedefle sınırla. Tek hedefli arama aynı tohumla aynı sonucu vermeye devam etsin.

KANIT: ZDT1-3 ve bir kısıtlı test fonksiyonunda hiperhacim, bilinen değere yakın; 5 tohum. Küçük sette en az 5 noktanın
çözücüyle doğrulanması: doğrulamadan sonra eğri hâlâ eğri mi?

TESLİM: kod, testler, arayüz, kısa kılavuz bölümü.
```

### C6 · Aerodinamik bağlantısı

```text
GÖREV C6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: C5.

AMAÇ: RCS iyileşirken taşıma ve sürüklemenin ne olduğunu görmek; C5'e ikinci hedef olarak bağlamak.

OKU: docs/arsiv/OPTIMIZATION_PLAN.md aşama 1, python/rka_py/geometry/uav.py parametreleri, C3 aile arayüzü.

YAP:
1. Girdap kafes yöntemi: taşıma eğimi, indüklenen sürükleme, moment eğimi; sürtünme için düz levha bağıntısı. Taşıyıcı
   yüzeyler parametrelerden doğrudan kurulur, üçgen ağdan çıkarılmaz.
2. Doğrulama: eliptik ve dikdörtgen kanatta bilinen sonuçlar; yayımlanmış bir kanat örneği.
3. Dış yüksek doğruluklu çözücüye köprü: ağ ve ayar dosyası yaz, sonucu oku. Programı ürüne gömme; lisansını not et.
4. Arayüzde geçerlilik: yalnız ses altı, küçük hücum açısı; şok ve ayrılma yok.

SINIR: genel amaçlı İHA ailesiyle sınırlı. Mutlak değil göreli karşılaştırma vaat et.

KANIT: 10-15 tasarımda hızlı yöntem ile dış çözücünün sürükleme sıralaması, Spearman en az 0,9. Dış çözücü koşuları sahibin
makinesinde; komutları hazırla.

TESLİM: modül, testler, doğrulama tablosu, C5'e bağlı örnek ödünleşim eğrisi.
```

### C7 · Aramada kendini yenileme

```text
GÖREV C7. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: B5, C2.

AMAÇ: Ara → en iyi ve en belirsiz adayları çöz → modeli güncelle → yeniden ara döngüsü.

OKU: optimize.py, acquire.py, training.py (resume), A7'nin ince ayar modu varsa o, surrogate_dataset.md "round" kuralı.

YAP:
1. Döngüyü bir "kampanya" kaydı olarak tasarla: her turda adaylar, çözümler, model sürümü, hedefin en iyi doğrulanmış
   değeri. Kapanıp açılınca kaldığı yerden sürer.
2. Her turda seçim: yarısı en iyi, yarısı en belirsiz (oran ayarlanabilir).
3. Güncelleme: kısa ince ayar; eski test setinde kötüleşme varsa yeni model reddedilir.
4. Durma: bütçe biter, iyileşme sınırın altına iner ya da kullanıcı durdurur. Her turdan önce bütçe gösterilir.

SINIR: otomatik harcama yok; toplam bütçe başta onaylanır ve aşılmaz. Çözülen adaylar test setine girmez.

KANIT: küçük sette, aynı toplam çözüm süresiyle tek seferlik arama ve döngü karşılaştırması: doğrulanmış en iyi tasarım, en
az 5 tohum.

TESLİM: kampanya kodu, arayüz, karşılaştırma, önerilen varsayılanlar.
```

### C8 · Türev tabanlı ince arama

```text
GÖREV C8. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A8.

AMAÇ: Genetik algoritmanın bulduğu adaydan başlayıp yerel iyileştirme.

OKU: A8'in türev fonksiyonu ve sınırları, optimize.py Evaluator, genetic.py.

YAP:
1. Kısıtlı yerel yöntem: SciPy SLSQP ya da güven bölgesi; sınırlar, hacim kısıtı ve kapsam kısıtı türevleriyle.
2. Hedefin sert "en büyük"ü yerine yumuşak en büyük; sonda gerçek istatistikle yeniden değerlendirme.
3. Güven bölgesi: adım, modelin eğitim verisinden uzaklaştığı ya da B3 bandının genişlediği yerde durur.
4. Birkaç farklı adaydan başlat; hepsi aynı çukura düşüyorsa söyle.

SINIR: RCS eğrisi salınımlıdır, yerel yöntem küçük çukurlara takılır. Karma (önce genetik, sonra yerel) yol beklenir.

KANIT: aynı model değerlendirme sayısında yalnız genetik ve karma yol, en az 5 tohum; en iyi 5 adayın çözücü doğrulaması.
Doğrulanmış kazanç yoksa varsayılan kapalı kalır.

TESLİM: kod, test, tablo, öneri.
```

## D. Veri

### D1 · Eldeki seti denetleme

```text
GÖREV D1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: uav2_egitim.h5 (~43 GB) eğitimden önce sağlam mı? Dosya sahibin Hugging Face deposunda ve TRUBA'dadır; senin
erişimin yoktur, betiği sahip çalıştırır.

OKU: python/rka_py/datagen/check.py (var olan denetim), dataset.py, docs/contracts/surrogate_dataset.md,
docs/validation/drive_shards.md, cluster/truba/hf_copy.py (tamlık kaydı).

YAP:
1. check.py'yi genişlet: boyut ve özet, tasarım ve bölüm sayıları, aynı tasarımın iki bölümde olması, NaN ve maske uyumu,
   yakınsama (max_rel_residual), yineleme aykırıları.
2. Yeni fizik denetimleri: saklı akımdan yeniden hesaplanan σ ile saklı σ farkı; |J|² payının en parlak 10 üçgende
   toplanması; PO'dan aşırı sapan örnekler.
3. Aykırıları silme, işaretle: gerçek keskin kenar etkisi olabilir.
4. 43 GB'ı belleğe almadan, tasarım tasarım oku; yarıda kesilirse sürsün. Çıktı: küçük JSON ve 1 sayfalık özet.
5. TRUBA için tek komutluk sbatch betiği; giriş düğümünde ağır iş çalıştırma.

SINIR: özgün dosyayı değiştirme, yalnız oku. Dosyanın bağlantısını ya da erişim anahtarını kayda yazma.

KANIT: bilerek bozulmuş küçük dosyada her denetimin uyarı verdiği testler; gerçek dosyanın özeti sahibinden gelince yorumu.

TESLİM: betik, komutlar, sonuç geldikten sonra "eğitime uygun / şu tasarımlar hariç uygun / değil" kararı.
```

### D2 · Test tasarımları

```text
GÖREV D2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Koşuyu sahip TRUBA'da başlatır.

AMAÇ: uav2'nin 32 test tasarımının çözülmesi ve tek dosyada toplanması. 8'i tam taramalıdır.

OKU: cluster/truba/README.md "Wide-range UAV: uav2", submit_datagen.sh, status.sh, collect.sh, config.sh.

YAP:
1. Betiği oku ve sahibin komutunu doğrula:
     EXCLUDE_NODES=barbun14,barbun73 TIME=0-03:00:00 QUEUE_SPLITS=test PROC_THREADS=28 PROC_MEM_GB=40 PROFILE=uav2 \
       bash cluster/truba/submit_datagen.sh run
   Önce kuru koşu (dry_sbatch.sh) ile ne göndereceğini göster. Tam taramalı 8 tasarımın 3 saate sığıp sığmadığını bitmiş
   eğitim tasarımlarının sürelerinden hesapla; sığmıyorsa süreyi değiştir.
2. Sahibe telefondan yapıştırılacak sıralı, tek satırlık komutlar ver: gönder, durum, hata bak, topla.
3. Toplanınca D1 denetimini bu dosyada da çalıştır; eğitim ve val kimlikleriyle çakışmayı kontrol et.

SINIR: TRUBA kurallarını bildiğini varsayma; emin olmadığın bölüm ve sınırı sahibine doğrulat. Başka kullanıcının ya da
başka işin dosyasına dokunma.

KANIT: 32 tasarım "ok", çakışma yok, denetim özeti. Çözülemeyen varsa kimliği ve nedeni.

TESLİM: komut listesi, sonra denetim sonucu.
```

### D3 · Veri seti sihirbazı

```text
GÖREV D3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Kullanıcı kod yazmadan kendi geometrilerinden veri seti üretsin. Bugün bunun için elle Python betiği gerekiyor.

OKU: docs/VERI_SETI_HAZIRLAMA.md (bugünkü elle yol ve kurallar), docs/contracts/surrogate_dataset.md,
python/rka_py/datagen/shard.py ve dataset.py (yazıcılar), backend/app/jobs.py, datasets.py, DatasetPage.tsx.

YAP:
1. Adımlar: geometri klasörü → parametre tablosu (CSV; yoksa dosya adları) → frekans ve açı → bölümler → ön denetim → çöz →
   paketle → Veri seti sayfasında göster.
2. Ön denetim çözmeden önce: birim/ölçek, kapalı yüzey, ağ yeterliliği, N, toplam süre, bellek ve disk tahmini, eksik ya da
   sabit parametre, tasarım sayısı için uyarı.
3. Çözümler var olan iş kuyruğundan gider; tek tasarımın hatası kalanı durdurmaz; yeniden başlatınca bitenler atlanır.
4. Bölümler tasarım bazında ve tekrarlanabilir. Çözüm için save_rwg ve save_coefficients gerekir (BS-07): sihirbaz içinde
   otomatik olsun.
5. Yazımı var olan shard yazıcısıyla yap, yeni biçim uydurma.

SINIR: disk dolarsa yarım dosya geçerli görünmesin.

KANIT: 6 farklı küçük STL ile gerçek çözücüden geçen otomatik test: sihirbaz → dosya → eğitim başlatma → tahmin.

TESLİM: kod, test, kılavuz; VERI_SETI_HAZIRLAMA.md'deki elle yol "ileri kullanım" olarak kalır.
```

### D4 · Çok frekanslı set

```text
GÖREV D4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4. Büyük koşudan önce maliyet onayı gerekir.

AMAÇ: Bir frekans bandında geçerli model için en ucuz yeterli veri setini tasarlamak.

OKU: python/rka_py/datagen/profiles.py, sampling.py (tasarım başına farklı frekans ve açı seçimi hazır), budget.py,
docs/arsiv/freq-hybrid.md, docs/arsiv/hybrid-subspace.md (açıların gereken sayısı gelen alanların rankından hesaplanır,
çözüm istemez).

YAP:
1. Açı sayısı: hedef cisimde save_rhs ile gelen alan matrisinin rankı; frekansa göre tablo.
2. Frekans adımı: Δf = c/(2D) kuralından başla; küçük örnekte 1, 1/2, 1/4 katını dene.
3. Her tasarımı her frekansta çözmek yerine frekansları tasarımlara dağıt; iki planı aynı bütçeyle karşılaştır.
4. Yeni profil (ör. uav3) yaz; budget ile çekirdek-saat, depolama ve farklı makinelerde ücret.
5. Ağ: her frekans kendi λ/10 ağıyla mı, tek ağla mı? Maliyet ve etiket hatası açısından karar ver.

SINIR: koşuyu başlatma.

KANIT: küçük sette iki planın hata karşılaştırması; gerçek set için maliyet aralığı ve bir pilot (3 tasarım) komutu.

TESLİM: profil, maliyet tablosu, pilot komutu, onay sorusu.
```

### D5 · İkinci ve üçüncü aile

```text
GÖREV D5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: D3.

AMAÇ: A7 için, birbirinden gerçekten farklı genel amaçlı iki parametrik aile.

OKU: python/rka_py/geometry/uav.py (yeniden ağlanan aile örneği), ship.py, meshcheck.py, slivers.py, datagen/meshes.py,
C3'ün aile arayüzü bittiyse o.

YAP:
1. Sahibine 4-5 aday sun ve ikisini seçtir. Öneriler: sivil sabit kanatlı uçak, çok pervaneli insansız araç, ticari gemi,
   uydu gövdesi ve paneli, kara aracı gövdesi. Gerçek bir ürünün ölçülerini kopyalama.
2. Her aile: 10-35 parametre, geçerlilik denetimi, kopuk ya da iç içe parça yok, sınır değerlerde de kapalı ağ.
3. En küçük ve en büyük tasarımların resimleri; 200 rastgele tasarımda ağ başarı oranı.
4. Profil, bütçe ve 2-3 tasarımlık pilot çözüm.

SINIR: tam üretimi başlatma; maliyeti hesapla ve onay iste.

KANIT: 200 tasarımın en az %98'inde geçerli ağ (diğerlerinin nedeni yazılı); pilotta yakınsama ve D1 denetimi temiz.

TESLİM: aile kodu, testler, resimler, bütçe.
```

### D6 · Veri sicili

```text
GÖREV D6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: "Bu model hangi veriyle, hangi haklarla, hangi çözücüyle eğitildi?" sorusunun tek tıkla yanıtı.

OKU: surrogate/rka_surrogate/card.py (file_info, build_card), backend/app/library.py, catalog.py, training.py
dataset_record, docs/contracts/surrogate_dataset.md.

YAP:
1. Dosya başına kayıt: kaynak, üreten, tarih, çözücü sürümü ve commit'i, ağ kuralı, SHA-256, hak durumu (ticari kullanılır /
   kullanılamaz / bilinmiyor), not.
2. Kayıt dosyanın yanında küçük JSON; içerik özeti büyük dosyada arka planda ve bir kez.
3. Eğitim başlarken hak durumu "kullanılamaz" ya da "bilinmiyor" ise uyar; model kartına yaz ve karttan dosyaya bağlantı ver.
4. Dosya değişirse özet tutmaz: kayıt geçersiz sayılır.
5. Eldeki setler için taslak kayıtlar: PRIME türevleri (kaynak geometri CC BY-SA 4.0 notuyla), uav1, uav2. TRUBA'da
   üretilenler
   J2 yanıtına kadar "bilinmiyor".

SINIR: hak durumu hakkında hukuki karar verme; yalnız kaydet.

KANIT: veri → eğitim → kart zincirinde kayıtların taşındığı test; değiştirilmiş dosyanın yakalandığı test.

TESLİM: kod, arayüz, testler, taslak kayıtlar.
```

## E. Çözücü

### E1 · Açık yüzeyde yakınsama

```text
GÖREV E1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Açık yüzeyde EFIE yinelemeli çözücü yakınsamayabiliyor (BS-13; 0,5 m levha, 3 GHz). Kullanıcı bunu bilmek zorunda
kalmamalı.

OKU: core/solver/README.md (gmres, fgmres, ilu0, sai, block_jacobi), apps/rka_solve/solve_job.cpp ("auto" seçimleri),
docs/muhendislik/DOGRULAMA.md, backend/tests/test_solver_choice.py.

YAP:
1. Sorunu yinele: levha, iki ağ sıklığı, 3 frekans; yakınsama eğrileri.
2. Ucuzdan pahalıya dene: restart büyütme, FGMRES + iç çözüm, ILU0 kaydırması, SAI deseni. Köklü çözüm (Calderón türü) bu
   paketin dışıdır; gerekirse yalnız öner.
3. "auto" seçimini iyileştir: küçük açık yüzeyde doğrudan çözücü; büyükte kazanan önkoşullandırıcı.
4. Yakınsamayan uyarım "başarılı" görünmesin: sonuç uyarısı zaten var, ekranda öne çıksın ve ne yapılacağını söylesin.

SINIR: kapalı cisimlerin sonuçları ve hızları değişmesin.

KANIT: levhada seçilen ayarla tol 1e-3'e ulaşma, doğrudan çözümle RCS farkı 0,1 dB altında; kapalı cisim testlerinde aynı
sonuç.

TESLİM: kod, test, BS-13'ün güncellenmesi.
```

### E2 · 1 milyon bilinmeyen kaydı

```text
GÖREV E2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: "1 milyon bilinmeyen çözer" cümlesinin yinelenebilir kanıtı (BS-10, SOL-08). Bugün tek koşu var: küre, 1 004 670
bilinmeyen, 4 çekirdek, 141 s, 7,2 GB, Mie'ye göre -0,19 dB.

OKU: core/mlfma/bench/bench_scaling.cpp, docs/muhendislik/DOGRULAMA.md bölüm 4-5, cluster/truba/scaling.sbatch.

YAP:
1. Küreyi ürünün kendi komutuyla (rka_solve, ölçüm programı değil) üç kez koştur: süre, tepe bellek, yineleme, Mie farkı.
2. N = 125 bin, 250 bin, 500 bin, 1 milyon eğrisi; süre ve belleğin büyüme üssü.
3. Genel İHA ailesinden bir tasarım: iki ağ sıklığı ve iki MLFMA doğruluğu (digits) ile; referans yoksa yakınsama farkını
   ver.
4. İş parçacığı verimi 1, 2, 4, 8, 16, 28: 4'ten fazlası sahibin kümesinde; tek komutluk betik hazırla.

SINIR: kapsayıcının belleği 15 GB; önce tahmin et, diğer işleri durdurma.

KANIT: ham kayıtlar docs/validation/results/ altında, tablo DOGRULAMA.md içinde, commit ve makine bilgisiyle.

TESLİM: kayıtlar, tablo, SOL-08 durumu, müşteriye söylenebilecek tek cümle.
```

### E3 · Önkoşullandırıcı

```text
GÖREV E3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: E2.

AMAÇ: Zor geometride (girinti, ince kanat, keskin kenar) toplam çözüm süresini azaltmak.

OKU: core/solver/README.md, include/rka/solver/sai.hpp, ilu0.hpp, inner_solve.hpp, block_gmres.hpp, core/mlfma yakın alan
matrisi.

YAP:
1. Kıyas kümesi: 5 genel cisim (küre, açık uçlu silindir, ince levha, İHA, köşeli kutu), 100-300 bin bilinmeyen. Küme ve
   ölçüt önceden sabit.
2. Zamanı ayır: kurulum, önkoşullandırıcı, çarpım, diğer.
3. Dene: SAI desen genişliği, kurulum süresinin açılara paylaşılması, düşük doğruluklu MLFMA ile iç çözüm (FGMRES), blok
   boyu, çok uyarımda altuzay geri dönüşümü.
4. Bir uyarım ve 40 uyarım için ayrı sonuç: çok uyarımda en iyi seçim değişir.

SINIR: sonuçlar tol içinde aynı kalmalı. Yineleme sayısı değil toplam süre ölçülür.

KANIT: 5 cisimde süre tablosu, 3 tekrar. Varsayılan ancak kümenin çoğunda kazanıyor ve hiçbirinde %10'dan fazla
kaybetmiyorsa değişir.

TESLİM: kod, kıyas betiği, tablo, varsayılan önerisi.
```

### E4 · GPU'da MLFMA

```text
GÖREV E4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: E2, F2.

AMAÇ: Matris-vektör çarpımını GPU'ya taşımak.

OKU: core/mlfma/README.md ve include/rka/mlfma/* (octree, leaf, translation, near_field), docs/contracts/mlfma_api.md,
CMakeLists.txt, Dockerfile. GPU'da yineleme için güncel belgeleri mutlaka oku, ezberden API yazma.

YAP:
1. Profil çıkar: yakın alan, yaprak toplama, seviye geçişleri, öteleme payları. Hangi adım GPU'ya değer?
2. Tasarım notu: teknoloji seçimi (CUDA, taşınabilir katman) ve lisans, dağıtım, Windows etkisi. Sahibine onaylat.
3. İlk parça: yakın alan (seyrek matris, çok uyarım birlikte). Ölç, sonra öteleme, sonra seviye geçişleri.
4. Aynı LinearOperator arayüzü; GPU yoksa bugünkü yol. Derleme seçeneği varsayılan kapalı.
5. Tek duyarlık nerede yeterli? Hata bütçesiyle göster.

SINIR: GPU'n yoksa GPU sonucu yazma; sahibin kiralık makinesinde çalışacak kıyas betiğini hazırla.

KANIT: işlemciyle fark MLFMA hata payının altında; 1 milyon bilinmeyende 1 ve 16 uyarım için süre, kurulum dahil; GPU
belleği.

TESLİM: kod, testler (GPU yoksa atlandığı görünür), kıyas tablosu, sonraki adım.
```

### E5 · Çok makineye dağıtma

```text
GÖREV E5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: E3.

AMAÇ: Tek makineye sığmayan problemler: ilk hedef 10 milyon bilinmeyen.

OKU: core/mlfma, core/solver (GMRES iç çarpımları), apps/rka_solve, cluster/truba/config.sh, E2 büyüme eğrisi.

YAP:
1. Tasarım notu: ağaç bölme (yapraklarda uzayda, üst seviyelerde yönde), iletişim hacmi tahmini, yük dengesi, bellek. Önce
   kâğıtta 10, 30, 80 milyon için bütçe çıkar. Sahibine onaylat.
2. Ucuz seçenekleri unutma: uyarımları makinelere dağıtmak bugün de mümkün; tek büyük bellekli makine kirası daha ucuz
   olabilir.
3. MPI ile ilerle: dağıtık yakın alan → dağıtık çarpım → dağıtık GMRES → sonuç yazımı. Her adım tek süreçle aynı sonucu
   verir.
4. Önce tek makinede 2-8 süreçle sına.

SINIR: MPI isteğe bağlı bağımlılık; olmadan derleme ve Windows etkilenmez.

KANIT: 1-8 süreçte aynı sonuç (test); sahibin kümesinde güçlü ve zayıf ölçekleme; 10 milyonluk kürede Mie farkı.

TESLİM: tasarım notu, kod, testler, sbatch betiği, E9 için güncel süre ve bellek öngörüsü.
```

### E6 · Malzeme

```text
GÖREV E6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Genel amaçlı elektromanyetik analiz için PEC dışında yüzeyler: önce yüzey empedansı, sonra homojen dielektrik (ör.
plastik gövde, anten kapağı, kompozit).

OKU: core/mom/include/rka/mom/assembler.hpp, core/common arayüzleri, docs/CONVENTIONS.md,
python/rka_py/analytic/mie.py (bugün yalnız PEC), docs/contracts/solver_cli.md.

YAP:
1. Önce doğruluk ölçeği: empedans küresi, dielektrik küre ve kaplı küre için Mie serisi; bağımsız yayımlanmış değerlerle
   karşılaştır.
2. Empedans sınır koşulu: formülasyon notu (işaret ve zaman kuralı CONVENTIONS ile aynı), yoğun MoM, sonra MLFMA.
3. Homojen dielektrik: iki bilinmeyenli yüzey formülasyonu (PMCHWT ya da Müller); seçimin gerekçesi, yakınsama.
4. Arayüz: yüzey bölgelerine malzeme atama, sonuç dosyasında kayıt. Vekil model PEC'e özgüdür; malzemeli işte model kapalı
   olsun.

SINIR: amaç doğru analizdir; belirli bir görünürlük sonucunu hedefleyen malzeme ya da kaplama tasarımı bu işin dışındadır.
PEC sonuçları bit düzeyinde aynı kalır.

KANIT: her malzeme türünde küre için 3 elektriksel boyda Mie farkı (sınır: PEC testlerindeki gibi RMS 0,4 dB); ağ
yakınsaması; empedans sıfıra giderken PEC'e yaklaşma.

TESLİM: her aşama ayrı; formülasyon notu, kod, testler, sözleşme güncellemesi.
```

### E7 · Ek çıktılar

```text
GÖREV E7. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Çözülmüş akımdan iki yeni çıktı: yakın alan haritası ve genişbant menzil profili.

OKU: core/mom/include/rka/mom/farfield.hpp, docs/contracts/result_hdf5.md, docs/validation/results/menzil_profili_10ghz.json
ve docs/validation/scripts (daha önce elle yapılmış menzil profili), frontend/src/pages/results/.

YAP:
1. Yakın alan: verilen düzlem ya da nokta kümesinde E ve H; yüzeye çok yakın noktada uyarı. Yeniden çözüm gerektirmez,
   saklı katsayılardan hesaplanır.
2. Menzil profili: birden çok frekansta çözülmüş işlerden; pencere, belirsiz olmayan menzil ve çözünürlük ekranda yazsın.
   Frekans adımı yetersizse uyar.
3. Her ikisi CSV ve HDF5 olarak alınabilir; grafikler uygulamanın ortak görünümünde.

SINIR: eski sonuç dosyaları açılmaya devam eder; yeni alanlar isteğe bağlıdır.

KANIT: kürede yakın alan, Mie serisiyle; uzakta yakın alanın uzak alan formülüne yaklaşması; iki küçük küreden oluşan
örnekte menzil tepelerinin yeri bilinen uzaklıkta.

TESLİM: kod, testler, arayüz, kılavuz bölümü.
```

### E8 · Uyarlamalı ağ

```text
GÖREV E8. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: E2.

AMAÇ: Her yeri λ/10 yapmak yerine hatanın büyük olduğu yeri sıklaştırmak; kullanıcıya "ağ yeterli" kanıtı vermek.

OKU: python/rka_py/geometry/meshops.py, cad.py, estimate.py, backend/app/optimize.py subdivide (düzgün bölme örneği),
docs/validation/results/edge_share_prime10.json, docs/muhendislik/DOGRULAMA.md ağ bölümü.

YAP:
1. Hata göstergesi: önce basit olanlar (akımın komşu üçgenler arası sıçraması, yük yoğunluğu, kenar yakınlığı), sonra iki
   ağlı
   artık. Gerçek hatayla sıra uyumunu ölç.
2. Yerel bölme: uyumlu ağ (asılı düğüm yok), üçgen niteliği korunur; CAD varsa yeni köşeler gerçek yüzeye oturur.
3. Döngü: çöz → işaretle → böl → çöz; RCS değişimi sınırın altına inince dur.
4. Bütçe sınırı: en çok N, en çok tur.

SINIR: uyarım açısına göre ağ değişirse çok açılı işte tek ağ gerekir; birleşik gösterge kullan.

KANIT: 3 cisimde hata - N eğrisi, düzgün sıklaştırmaya karşı; aynı hataya en az %30 daha az bilinmeyenle ulaşma hedefi.
Tutmazsa yalnız göstergeyi "ağ kalitesi haritası" olarak ürüne al.

TESLİM: kod, testler, eğriler, arayüz önerisi.
```

### E9 · Tam ölçek

```text
GÖREV E9. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: E4, E5. Yatırım kararı için ön çalışmadır.

AMAÇ: 200 m² yüzeyli genel bir cismi 10 GHz'de çözmenin (λ/10 ile ~77 milyon bilinmeyen) süre, bellek ve ücretini güvenilir
biçimde öngörmek ve gidilip gidilmeyeceğine karar verdirmek.

OKU: E2, E3, E4, E5 ölçümleri; docs/IS_PAKETLERI.md E9 notu (bellek öngörüsü ~550 GB, yalnız doğrusal büyüme varsayımı).

YAP:
1. Önce kürede 10 ve 30 milyon: çarpım süresi, bellek, yineleme. Sonra genel, girintili bir cisimde yineleme artışı.
2. Öngörüyü üç parçaya ayır (kurulum, çarpım, yineleme) ve aralık ver; tek sayı verme.
3. Seçenekleri aynı tabloda karşılaştır: tam çözüm, λ/8 ağ + yüksek mertebeli bazlar, λ/20 gereken yerlerin yerel
   sıklaştırılması, yüksek frekans yöntemiyle melez, vekil model + seyrek çözüm.
4. Vekil model tarafı: bu boyda kaç token, tasarım başına kaç bağımsız uyarım (~2(ka)², sektör için daha az), veri setinin
   maliyeti.
5. Donanım senaryoları: kiralık büyük bellekli makine, küme, GPU; güncel fiyat kaynaklarıyla.

SINIR: gerçek bir askeri platformun geometrisini kullanma; genel, parametrik gövdeyle çalış.

KANIT: 10 ve 30 milyonluk koşuların önceki öngörüyle farkı.

TESLİM: 3-5 sayfalık karar notu: öneri, maliyet aralığı, en büyük 3 belirsizlik.
```

## F. Hesap altyapısı

### F1 · SSH ile uzakta eğitim

```text
GÖREV F1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Uygulamadan, tanımlı bir GPU makinesinde eğitim başlatmak, izlemek, durdurmak ve modeli geri almak. Bugün SSH hedefi
yalnız çözüm yapıyor.

OKU: docs/HESAP_HEDEFLERI.md ("Eksikler" bölümünde gereken dosyaların listesi var), backend/app/targets/base.py, ssh.py,
training.py (TrainingManager), train_worker.py, backend/tests/fake_ssh.py, test_targets_ssh.py.

YAP:
1. SshTarget.kinds içine train: çalışma klasörünü gönder, sabit betikle başlat, status.json, metrics.jsonl, progress.json ve
   train.log dosyalarını poll ile getir, stop_request yaz, bitince last.ckpt ve en iyi modeli getir.
2. Hedefte aynı sürüm kod ve Python ortamı: nasıl doğrulanacak (sürüm + commit denetimi), yoksa açık hata.
3. Veri dosyası hedefteki yoluyla (paths) çözülsün; 40 GB'ı sessizce kopyalama.
4. Bağlantı kopması, uygulamanın kapanması, hedefin yeniden başlaması: eğitim sürer, sonra bulunur. En çok bir kez başlar.
5. Arayüz: yeni eğitimde makine seçimi, canlı eğriler, "bağlantı yok" durumu.

SINIR: güvenlik kuralları aynı: API'den komut, yol ya da makine adı alınmaz; indirilen model yalnız veri olarak açılır.

KANIT: gerçek bir yerel sshd ile baştan sona test (küçük CPU eğitimi): başlat, bağlantıyı kes, yeniden bağlan, durdur,
sürdür,
modeli al. Taklit ssh testi tek başına yetmez.

TESLİM: kod, testler, HESAP_HEDEFLERI.md ve kılavuz güncellemesi, JOB-05 durumu.
```

### F2 · Gerçek GPU denemesi

```text
GÖREV F2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Makineyi sahip kiralar ve kapatır.

AMAÇ: Kurulum, tahmin ve kısa eğitimin gerçek bir NVIDIA kartında çalıştığını görmek (BS-02, BS-03, OPS-04).

OKU: docs/KURULUM.md "GPU sunucusu" ve "Linux", tools/rka, compose.gpu.yaml, Dockerfile (TORCH_VARIANT),
desktop/crest_desktop/
remote.py ve remote.sh, surrogate/rka_surrogate/tools/gpu_profile.py.

YAP:
1. Kiralamadan önce: en az gereken kart, disk, sürücü; toplam süre ve ücret üst sınırı. Güncel fiyatı kaynağından al.
2. Tek betik: sistem bilgisi → kurulum → rka doctor → küçük çözüm → tahmin (sentetik model) → 200 adım eğitim → gpu_profile →
   tek özet dosyası. Her adımın süresi ve hatası yazılır; bir adım bozulsa da sonrakiler denenir.
3. Özet dosyasında anahtar, adres ve kullanıcı adı bulunmasın.
4. Sahibe telefondan izlenebilir, 10 adımı geçmeyen yol; sonunda "makineyi kapat" hatırlatması.
5. Gelen özetle hataları düzelt, ikinci deneme için kısa betik ver.

SINIR: gizli veri ve gerçek model bu denemede gönderilmez.

KANIT: özet dosyası; KURULUM.md "Ne denendi" tablosunun gerçek sonuçla güncellenmesi.

TESLİM: betik, yönerge, düzeltmeler, ölçülen adım süreleri.
```

### F3 · Büyük dosya taşıma

```text
GÖREV F3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: F1.

AMAÇ: 40 GB'lık veri dosyasını uzak makineye güvenle ve kesintiden kaldığı yerden taşımak; eskileri temizlemek.

OKU: backend/app/targets/ssh.py (place, file_digest, parça gönderme), HESAP_HEDEFLERI.md "Büyük veri" ve "Önbellek
temizliği",
autotune.py (stage_dir, copy_with_progress).

YAP:
1. İçerik özetini diske kaydet (boyut + değişme zamanı + özet); 40 GB'ı her seferinde okuma.
2. Parça parça gönderme, sonda özet denetimi, ilerleme ve kalan süre, bant sınırı, iptal.
3. Hedefte yer denetimi başlamadan; yetmezse ne kadar eksik olduğunu söyle.
4. Önbellek ekranı: dosyalar, boy, son kullanım; yalnız kullanıcının seçtiğini siler, çalışan işin dosyasını silmez.
5. Terk edilmiş iş klasörlerini listele ve onayla temizle.

SINIR: root klasörünün dışına asla yazma ve silme; bağlantı (symlink) tuzaklarını sına.

KANIT: yerel sshd ile 1 GB dosyada 3 kez rastgele kesinti ve sürdürme; bozulmuş parçanın yakalanması. 40 GB denemesi sahibin
makinesinde, tek komutla.

TESLİM: kod, testler, arayüz, belge.
```

### F4 · Maliyet göstergesi

```text
GÖREV F4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: F2.

AMAÇ: Çözüm, veri üretimi, eğitim ve optimizasyon başlamadan süre, bellek, disk ve (kiralık makinede) ücret tahmini.

OKU: python/rka_py/geometry/estimate.py, python/rka_py/datagen/budget.py, surrogate/rka_surrogate/gpu_cost.py,
backend/app/autotune.py (kısa ölçüm), components/EstimatePanel.tsx.

YAP:
1. Tek bir tahmin arayüzü; dört iş türü için aralık (iyimser - kötümser) ve dayanağı ("bu makinede ölçüldü" / "genel
   katsayı").
2. Biten işlerden öğrenme: gerçek süre ve bellek yerel kayda yazılır, katsayılar makineye göre güncellenir.
3. Hedef tanımına isteğe bağlı saat ücreti (targets.json); para birimi kullanıcının yazdığı gibi.
4. Bellek yetmiyorsa iş başlamadan uyar ve seçenek sun.

SINIR: tahmin güvence değildir; ekranda böyle yazsın. Ölçüm kayıtları bilgisayardan çıkmaz.

KANIT: en az 10 farklı küçük-orta işte tahmin aralığının gerçek değeri kapsama oranı; öğrenmeden önce ve sonra.

TESLİM: kod, testler, arayüz, sapma tablosu.
```

### F5 · Küme (Slurm) desteği

```text
GÖREV F5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: F1.

AMAÇ: Uygulamadan Slurm kümesine iş göndermek.

OKU: backend/app/targets/base.py ve ssh.py, cluster/truba/*.sbatch ve config.sh (gerçek kümede öğrenilmiş dersler),
docs/DATA_GENERATION.md bölüm 9 "Sorun giderme", docs/KURULUM.md "Küme (Apptainer)".

YAP:
1. Yeni hedef türü: slurm; SSH taşıma katmanını yeniden kullanır. submit = sbatch, poll = squeue/sacct, stop = scancel.
2. Durumlar: kuyrukta (neden ve tahmini başlama), çalışıyor, bitti, süre doldu, bellek yetmedi, düğüm hatası. Sürdürülebilir
   işlerde süre dolunca kaldığı yerden yeniden gönderme (sınırlı sayıda).
3. Ayar dosyasında bölüm, hesap, süre, çekirdek kuralı, imaj yolu; kümeye özel kurallar kodda sabit olmasın.
4. Sorgu sıklığı nazik olsun; giriş düğümünde hesap yapılmasın.

SINIR: taklit Slurm komutlarıyla test et; gerçek kümede denenmeden "destekleniyor" yazma.

KANIT: her durum için taklit test; sahibin kümesinde bir küçük çözüm ve bir kısa eğitim (yönerge ve özet betiğiyle).

TESLİM: kod, testler, örnek ayar, yönerge, OPS-05 durumu.
```

### F6 · Ortak sunucu

```text
GÖREV F6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: G5.

AMAÇ: Ekip tek sunucuyu kullansın: adil sıra, kota, birbirinin işini görmeme.

OKU: backend/app/jobs.py (JobManager, hedef başına sıra), training.py, optimize.py (aynı anda tek koşu), sysmon.py, G5'in
kullanıcı modeli.

YAP:
1. İşe sahip bilgisi ve görünürlük (özel / ekip). Eski işler yöneticiye ait sayılır.
2. Adil sıralama: kullanıcılar arası dönüşümlü, öncelik yalnız yönetici; uzun eğitim kısa çözümü günlerce bekletmesin.
3. Kota: eşzamanlı iş, disk, günlük hesap süresi; aşınca açık ileti.
4. Yönetici ekranı: sıra, kaynak kullanımı, durdurma; her işlem audit kaydına.
5. Aynı anda birden çok tarayıcıda canlı ilerleme.

SINIR: bir kullanıcının dosya yolunu ya da sonucunu kimlik tahmin ederek açması mümkün olmasın; bütün uçlar için yetki testi.

KANIT: iki kullanıcıyla eşzamanlı baştan sona test; bütün API uçlarını dolaşan yetki testi (openapi.json'dan üretilir).

TESLİM: kod, testler, yönetici kılavuzu.
```

## G. Uygulama ve kullanım

### G1 · Baştan sona yol gösterme

```text
GÖREV G1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Ürünü ilk kez açan mühendis sıradaki adımı ekrandan anlasın.

OKU: docs/KULLANIM_KILAVUZU.md, frontend/src/App.tsx, components/Shell.tsx, Layout.tsx, pages/*. Uygulamayı çalıştır ve
zinciri
tarayıcıda kendin baştan sona dene; takıldığın yerleri not et.

YAP:
1. Proje ekranı: geometri, ağ, çözüm, veri seti, model, optimizasyon, doğrulama, rapor. Her adımda durum (yapılmadı, sürüyor,
   hazır, sorunlu) ve tek bir "sıradaki iş" düğmesi.
2. İki giriş: "yalnız analiz yapacağım" ve "tasarım iyileştireceğim"; gereksiz adımlar gizlenir.
3. Boş ekranlar ne yapılacağını bir cümleyle söyler; hata iletileri çözüm önerir.
4. Adım koşulları sunucuda hesaplansın, arayüz tahmin etmesin.

SINIR: arayüz sade kalsın: yeni renk ya da bileşen ailesi yok, uzun açıklama yok. Mevcut sayfa adresleri çalışmaya devam
eder.

KANIT: boş bir veri klasöründen başlayıp yalnız ekrandaki yönlendirmeyle ilk RCS eğrisine ulaşan otomatik tarayıcı testi;
telefon ve masaüstü genişliğinde, açık ve koyu temada, iki dilde ekran görüntüleri.

TESLİM: kod, testler, önce-sonra görüntüleri.
```

### G2 · Hazır örnek proje

```text
GÖREV G2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4.

AMAÇ: Kurulumdan sonra 10 dakika içinde, internetsiz, anlamlı bir sonuç.

OKU: desktop/packaging/stage.py ve installer.iss (kurucu ne içeriyor), backend/app/datasets.py import yolu, kılavuz bölüm 4,
THIRD_PARTY_NOTICES.md.

YAP:
1. İçerik: küçük genel geometri, çözülmüş sonuç, küçük veri seti, küçük model, hazır bir optimizasyon koşusu ve doğrulaması.
   Hepsi bizim ürettiğimiz, hakları temiz; PRIME türevi ve tanıtım modeli (abupt) YOK.
2. Boy: kurucuya eklenen en çok 50 MB. Sığmıyorsa içeriği küçült, indirme ekleme.
3. "Örnek projeyi aç" düğmesi: kopya olarak açılır, bozulsa da yeniden açılabilir; kullanıcının verisiyle karışmaz.
4. Kısa tur: 5 adım, atlanabilir.
5. Örneği üreten betik depoda bulunsun ve aynı sonucu versin.

SINIR: örnek modelin doğruluğu kartta açıkça yazılı; "gerçek iş için değildir" notu.

KANIT: ağ erişimi kapalı kapsayıcıda temiz kurulum → örnek → sonuç testi ve süresi.

TESLİM: örnek paket, üretici betik, test, kılavuz bölümü.
```

### G3 · Otomatik rapor

```text
GÖREV G3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Bir iş, tasarım karşılaştırması ya da optimizasyon koşusundan müşteriye verilebilir PDF.

OKU: backend/app/results_bundle.py (zip paketi), results_checks.py (uyarılar), routers/exports.py, optimize.py
verification_view, THIRD_PARTY_NOTICES.md.

YAP:
1. Yöntem seç: sunucuda, internetsiz, Windows kurucusunda da çalışan ve lisansı uygun bir PDF yolu. Seçenekleri boy ve
   lisansla
   karşılaştırıp birini gerekçeyle seç.
2. İçerik: kapak (kullanıcının kurum adı ve logosu isteğe bağlı), geometri görünümü, ayarlar, ağ yeterliliği, RCS
   grafikleri ve
   tablo, yakınsama, UYARILAR, modelse doğruluk ve geçerlilik aralığı, sürüm ve özet değerleri.
3. Türkçe ve İngilizce; Türkçe karakterler ve ondalık virgül doğru.
4. Uyarılar gizlenemez: yakınsamayan ya da aralık dışı sonuç raporun ilk sayfasında görünür.

SINIR: raporda ürünün yöntem ayrıntıları (ağ mimarisi, eğitim ayarı) bulunmaz. Uygunluk ve belge iddiası yok.

KANIT: aynı işten iki rapor, tarih dışında aynı; 4 örnek raporun sayfa görüntülerini açıp taşma ve okunurluğu gözle denetle.

TESLİM: kod, testler, örnek raporlar.
```

### G4 · Kullanıcı denemesi

```text
GÖREV G4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: G1, I1. Görüşmeleri sahip yapar.

AMAÇ: Ekip dışından 2-3 mühendisin ürünü yardımsız kullanıp kullanamadığını görmek.

OKU: G1'in akışı, docs/KULLANIM_KILAVUZU.md.

YAP (hazırlık):
1. Katılımcı tanımı ve kısa davet metni.
2. 45 dakikalık görev kâğıdı: "şu geometrinin şu frekansta RCS'ini bul", "iki tasarımı karşılaştır", "şu sonuca güvenir
   misin,
   neden?". Görev, düğme adı söylemesin.
3. Gözlem formu: takılma yeri, süre, yanlış yorum, katılımcının sözü. Gözlemcinin ne zaman yardım edeceği kuralı.
4. Kayıt ve kişisel veri için kısa izin metni taslağı.

YAP (denemeden sonra): notları grupla; her bulguya önem (işi durdurdu / yavaşlattı / rahatsız etti) ver; ilk gruptakileri
düzelt,
kalanları listele.

SINIR: katılımcı adları depoya girmez. 2-3 kişiden yüzde çıkarma.

KANIT: bulgu listesi; "işi durdurdu" bulgularının düzeltme commit'leri.

TESLİM: deneme seti, sonra bulgu raporu ve düzeltmeler.
```

### G5 · Kullanıcı hesapları ve yetki

```text
GÖREV G5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Tek erişim anahtarı yerine kişiye ait hesap ve roller; tek kullanıcılı masaüstü aynı kolaylıkta kalsın.

OKU: backend/app/http_security.py, main.py, audit.py, tunnel_auth.py, settings.py, docs/GUVENLIK.md,
backend/tests/test_security_*.

YAP:
1. Tehdit notu (1 sayfa): kim, neye erişmek isteyebilir; kapalı ağda parola sıfırlama nasıl olur. Sahibine onaylat.
2. Roller: yönetici, mühendis, izleyici. İzin tablosu her API ucu için açıkça yazılı; tabloda olmayan uç reddedilir.
3. Parola: kanıtlanmış bir kütüphaneyle Argon2id ya da scrypt; deneme sınırı; oturum süresi ve iptali. Kendi şifrelemeni
   yazma.
4. Betikler için kişiye bağlı, sınırlı ve iptal edilebilir erişim anahtarı (G7 kullanır).
5. Kurum dizini (LDAP/OIDC) için yalnız arayüz bırak, uygulama.
6. Her oturum ve yetki değişikliği audit kaydına.

SINIR: masaüstü ve eski tek anahtarlı kurulum çalışmaya devam eder. WebSocket, indirme ve statik uçlar unutulmasın.

KANIT: openapi.json'daki her uç x her rol için otomatik test; oturum çalma, istek sahteciliği ve deneme sınırı testleri.

TESLİM: kod, testler, GUVENLIK.md, yönetici kılavuzu.
```

### G6 · Proje paylaşma ve karşılaştırma

```text
GÖREV G6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: G5.

AMAÇ: Tasarımların sürümlerini tutmak, iki sürümü yan yana görmek, ekipte paylaşmak.

OKU: backend/app/storage.py, results_bundle.py, demo.py current_difference (akım farkı), frontend/src/pages/ResultsPage.tsx,
lib/rcsSeries.ts.

YAP:
1. Sürüm: geometri + ayar + sonuç özetlerinin değişmez kaydı, ad ve not. Dosyalar kopyalanmaz, özetle bağlanır.
2. Karşılaştırma: parametre farkı, RCS eğrileri ve farkı, aynı açıda sektör ortalaması, yüzey akımı farkı (ağlar farklıysa
   yüzeye izdüşümle; bunun hatasını yaz).
3. Ayarları farklı iki sonuç (ağ, formülasyon) karşılaştırılırken uyar.
4. Paylaşım: ekip içi görünürlük, salt okunur; dışarıya dosya olarak (bundle) alma ve başka kurulumda açma.
5. Silinmek istenen dosya bir sürüme bağlıysa uyar.

SINIR: içe alınan paket güvenilmezdir; var olan HDF5 ve zip denetimlerinden geçer.

KANIT: dışa al → temiz kurulumda aç → aynı sayılar testi; iki sürüm karşılaştırmasının arayüz testi.

TESLİM: kod, testler, kılavuz bölümü.
```

### G7 · Betik arayüzü

```text
GÖREV G7. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Mühendis arayüzdeki ana işleri Python betiğiyle yapabilsin.

OKU: docs/contracts/rest_api.md ve openapi.json, tools/release/make_openapi.py, python/rka_py/io/results.py (ResultFile).

YAP:
1. Küçük, bağımsız bir paket (ör. crest_client): bağlan, geometri yükle, çöz, bekle, sonucu NumPy dizisi olarak al, model
   tahmini, optimizasyon başlat ve doğrula. Yalnız standart kütüphane + NumPy + h5py.
2. Anlaşılır hatalar: sunucunun iletisi aynen; bağlantı koparsa sürdürme; işi iki kez başlatmama.
3. Erişim anahtarı ortam değişkeni ya da dosyadan; betiğe yazılması örneklerde bulunmasın.
4. 4 örnek betik: tek çözüm, parametre taraması, kendi veri setini üretme, optimizasyon + doğrulama.
5. Kararlılık sözü: hangi uçlar sürümler arası korunur, hangileri deneysel.

SINIR: paket adı ve PyPI'da yayımlama sahibin kararı; yayımlama yapma. Sunucu kodunu kopyalama.

KANIT: örneklerin hepsi otomatik testte gerçek sunucu ve çözücüyle koşar; istemci ile openapi.json uyuşmazlığını yakalayan
test.

TESLİM: paket, örnekler, testler, kısa belge.
```

### G8 · CAD bağlantısı

```text
GÖREV G8. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: C3, G7.

AMAÇ: Parametrik CAD modelinden parametre değiştirip geometriyi otomatik almak; en iyi tasarımı CAD'e geri vermek.

OKU: C3'ün "parametre JSON → geometri" arayüzü, python/rka_py/geometry/cad.py, geom_worker.py, G7 istemcisi.

YAP:
1. Hangi CAD? Sahibine sor; yanıt yoksa betiklenebilir ve ücretsiz bir program ve STEP ile başla, ticari CAD için aynı
   arayüzü
   belgele.
2. Köprü CAD'in bilgisayarında çalışır: parametreyi uygula → yeniden oluştur → STEP yaz → denetle. Uygulama CAD'i içermez.
3. Hatalar: yeniden oluşturma başarısız, açık yüzey, birim uyuşmazlığı, lisans yok. Her biri aday için "geçersiz tasarım"
   sayılır, arama sürer.
4. Dönüş: seçilen tasarımın parametreleri CAD'e uygulanır ve geri okunup karşılaştırılır.
5. Tasarım başına süre ve paralellik sınırı.

SINIR: CAD programının lisans koşullarını (otomasyon, sunucu kullanımı) not et; aşma.

KANIT: 20 rastgele parametre kümesinde gidiş dönüş; geometri farkı tolerans içinde; küçük bir optimizasyon baştan sona.

TESLİM: köprü, örnek model, testler, kurulum yönergesi.
```

## H. Doğrulama ve geçerleme

### H1 · Yayımlanmış ölçümler

```text
GÖREV H1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku.

AMAÇ: Çözücüyü herkesin bildiği ölçümlerle karşılaştırmak: ogive, badem, çift ogive, koni-küre.

OKU: validation/README.md, benchmarks.py, compare.py, docs/vv/VV_PLAN.md, docs/muhendislik/DOGRULAMA.md,
docs/validation/scripts/austin_study.py. validation/reference/ bugün boştur; geometriler yeniden kurgulanmıştır.

YAP:
1. Referansı bul: özgün yayın ve herkese açık kıyas depoları. Her veri için kaynak, sayısal tablo mu yoksa grafikten okuma
   mı, hak
   durumu. Hakkı belirsiz veriyi depoya koyma; indirme betiği ve özet yaz.
2. Geometriyi yayındaki denkleme göre denetle; farklıysa düzelt ve etkisini göster.
3. Her vakayı iki ağ sıklığında çöz; ağ yakınsaması hatası ölçüm farkından küçük olmalı.
4. Karşılaştırma: RMS dB, sektör ortalaması, tepe yerleri; ölçümün kendi belirsizliği ve açı kayması not edilir.
5. Uyuşmazlığı gizleme, açıkla ya da "açıklanamadı" yaz.

SINIR: sonucu ölçüme uydurmak için ayar yapma; kaydırma uygulanırsa iki sonucu da göster.

KANIT: her cisim ve frekans için hata tablosu, grafikler, yeniden üreten tek komut.

TESLİM: betikler, sonuçlar, DOGRULAMA.md bölümü, sahibinden gerekenler (ör. bir yayına erişim).
```

### H2 · Model doğruluk raporu

```text
GÖREV H2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: A4.

AMAÇ: Sürümü, verisi ve sınırları belli, başkasının yineleyebileceği doğruluk raporu (ML-07).

OKU: surrogate/rka_surrogate/card.py, evaluate.py, report.py, metrics.py, current_metrics.py, docs/vv/VV_PLAN.md.

YAP:
1. Tek komut: model + test dosyası → rapor (JSON ve PDF/HTML). Dosya özetleri ve kod sürümü içinde.
2. İçerik: akım hatası, RCS hatası dağılımı (ortalama, medyan, %90, en kötü), sektör ortalaması, derin çukurlarda dB'nin
   yanıltıcılığı, tasarım sıralaması, polarizasyon ve açıya göre kırılım, güven bandının kapsaması, PO ve basit model tabanı.
3. Hatanın parametre uzayında nerede büyüdüğü; en kötü 5 tasarımın görüntüsü.
4. Etiketlerin kendi hatası (H3) ayrı satırda: model bundan iyi olamaz.
5. İki sürüm: iç rapor (ayrıntılı) ve müşteri özeti (yöntem ayrıntısı yok).

SINIR: istenen sonucu veren ölçüyü seçme; ölçüler önceden sabit. Bağımsız doğrulama yerine geçmez, bunu yaz.

KANIT: raporu temiz bir ortamda yeniden üretip aynı sayıları alma.

TESLİM: komut, şablon, A4 modelinin raporu.
```

### H3 · Ağ yakınsaması

```text
GÖREV H3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: E2.

AMAÇ: Eğitim etiketlerinin kendi hatası ne kadar? λ/10 ağ, MLFMA doğruluğu ve çözücü toleransı ayrı ayrı.

OKU: docs/validation/drive_shards.md, docs/validation/scripts/austin_study.py ve results/austin_study.json,
backend/app/optimize.py subdivide, python/rka_py/datagen/meshes.py.

YAP:
1. Örneklem: uav2'den parametre uzayını kaplayan 5 tasarım; her birinde 6 açı x 2 polarizasyon.
2. Ağ: λ/8, λ/10, λ/14; mümkünse λ/20. Üçten az sıklıkla yakınsama derecesi iddia etme.
3. Aynı ağda MLFMA digits 3 ve 4; tol 1e-3 ve 1e-4.
4. Hata: RCS (dB ve göreli), yüzey akımı (ortak noktalarda), sektör ortalaması.
5. Büyük N sahibin kümesinde: tek komutluk iş ve bellek/süre tahmini hazırla.

SINIR: 5 tasarımdan bütün sete genelleme yaparken aralık ver.

KANIT: hata bütçesi tablosu: hangi kaynak baskın, toplam etiket hatası; frekans başına.

TESLİM: betikler, tablo, "λ/10 bu iş için yeterli mi" yanıtı, H2'ye girecek sayı.
```

### H4 · Ticari çözücüyle karşılaştırma

```text
GÖREV H4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: H1. Ticari yazılımı sahip ya da bir ortak
çalıştırır.

AMAÇ: Müşterinin tanıdığı bir yazılımla aynı problemde aynı sonucu gösterebilmek.

OKU: validation/benchmarks.py, compare.py, docs/CONVENTIONS.md.

YAP:
1. Lisans önce: hangi yazılıma erişim var, lisansı karşılaştırma sonucu yayımlamaya izin veriyor mu? Sahibine sorulacak net
   sorular yaz.
2. Paket: 5 genel cisim; aynı ağ dosyası, frekans, açı, polarizasyon tanımı (işaret ve açı çevirisi tablosu) ve beklenen
   çıktı
   biçimi. Çalıştıran kişi yorum yapmak zorunda kalmasın.
3. Okuyucu: dışa aktarılan metin dosyasını bizim biçime çevirir; birim ve polarizasyon sırasını kürede kendi kendine
   denetler.
4. Karşılaştırma: RCS farkı, mümkünse akım; süre yalnız aynı makine ve aynı doğruluktaysa.

SINIR: yazılım adını ve sonuçları, lisans izni doğrulanmadan hiçbir dış belgeye yazma.

KANIT: 5 cisimde fark tablosu; kürede iki yazılımın da Mie'ye farkı.

TESLİM: paket, okuyucu, sonuç gelince rapor.
```

### H5 · Bağımsız doğrulama

```text
GÖREV H5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: H1, H2. Anlaşmayı ve imzayı sahip yürütür.

AMAÇ: Ekip dışından birinin ürünü kendi başına sınayıp imzalı görüş vermesi.

OKU: docs/vv/VV_PLAN.md, docs/muhendislik/STP.md, DOGRULAMA.md.

YAP:
1. Görev tanımı: kapsam, sınanacak iddialar, kabul ölçütleri, kör testler (sonucunu bizim bilmediğimiz geometri), teslimler,
   bağımsızlık koşulları.
2. Değerlendirici paketi: kurulum, lisans anahtarı ya da süreli sürüm, test planı, örnek veri, sonuç formu, soru kanalı.
3. Kör test düzeni: değerlendirici referansı elinde tutar, biz tahmini önce teslim ederiz; dosya özetleri değiş tokuş edilir.
4. Aday kurum türleri ve seçim ölçütleri. Kişi adı ve iletişim bilgisi depoya girmez.
5. Gizlilik sözleşmesi için avukata götürülecek madde listesi.

SINIR: yöntem ayrıntısı pakette bulunmaz. Kimseyle iletişime geçme.

KANIT: paketin, ürünü bilmeyen biri gibi davranarak temiz makinede baştan sona denenmesi.

TESLİM: görev tanımı taslağı, paket, form, sahibin yapacakları.
```

### H6 · Kendi ölçümümüz

```text
GÖREV H6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: H5. Ölçümü bir laboratuvar yapar.

AMAÇ: Geometrisi tamamen bizde olan basit bir metal cismin yankısız odada RCS ölçümü ve hesapla karşılaştırması.

OKU: validation/compare.py, docs/muhendislik/DOGRULAMA.md, H1'in ölçüm belirsizliği notları.

YAP:
1. Cisim önerisi: önce metal küre (kalibrasyon), sonra kolay üretilen bir genel cisim; boy, frekans ve odanın uzak alan
   koşulu birlikte hesaplanır.
2. Ölçüm öncesi hesap: beklenen RCS, açıya duyarlık (1° yanlış yerleştirmenin etkisi), üretim toleransının etkisi.
3. Laboratuvara sorular: frekans, dinamik aralık, arka plan çıkarma, tutucu etkisi, kalibrasyon, veri biçimi, belirsizlik,
   ücret.
4. Karşılaştırma planı ölçümden ÖNCE yazılır: hizalama nasıl yapılacak, hangi fark kabul.
5. Üretim çizimi için STEP ve tolerans listesi; üretilen parçanın ölçüsü alınınca yeniden hesap.

SINIR: fiyatları uydurma, teklif iste metni hazırla. Kimseye gönderme.

KANIT: hesap ve ölçüm eğrisi belirsizlik bantlarıyla; bantlar ayrık çıkarsa nedenlerinin incelenmesi.

TESLİM: ölçüm planı, soru listesi, ön hesaplar, karşılaştırma betiği.
```

## I. Kurulum, lisans, güvenlik, kalite

### I1 · Gerçek Windows denemesi

```text
GÖREV I1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Denemeyi sahip kendi bilgisayarında yapar.

AMAÇ: Kurucunun gerçek bir Windows 10/11 bilgisayarda çalıştığını görmek (BS-01, DSK-03).

OKU: docs/KURULUM.md "Windows masaüstü uygulaması", .github/workflows/desktop.yml, desktop/packaging/installer.iss,
desktop/tests/windows_check.py, desktop/crest_desktop/paths.py (günlük yerleri).

YAP:
1. En son başarılı derlemenin kurucusunun yerini bul; sürüm ve özet değerini yaz.
2. Sahibe 12 adımı geçmeyen liste: indir, kur (imzasız uyarısında ne yapılır), aç, küre örneği, sonucu gör, kapat-aç, veri
   duruyor
   mu, gmsh'siz ve gmsh'li STEP yükleme, kaldır. Her adımda beklenen görüntü.
3. Sorun toplama: tek tıkla, kişisel yol ve anahtar içermeyen tanı dosyası. Yoksa uygulamaya ekle.
4. Gelen görüntü ve tanı dosyasından hatayı bul, düzelt, yeni kurucu derlet, yalnız kalan adımları yeniden denet.
5. Yaygın engeller için önceden test: Türkçe karakterli kullanıcı adı, yönetici olmayan hesap, boşluklu yol, dolu port.

SINIR: sahibin bilgisayarında onaysız hiçbir şey çalıştırma.

KANIT: bütün adımların tamamlandığı görüntüler; KURULUM.md tablosu güncel; BS-01 kapalı.

TESLİM: liste, düzeltmeler, son kurucunun yeri.
```

### I2 · Ağlayıcı lisansı

```text
GÖREV I2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Kararı sahip verir.

AMAÇ: gmsh (GPL) ile kapalı kaynak satış sorununu çözmek. Kurucu gmsh'yi içermiyor, kullanıcı isterse indiriyor; ama
Python kodu
onu kütüphane olarak çağırıyor, hukuki durum açık.

OKU: THIRD_PARTY_NOTICES.md, desktop/packaging/components.txt, gmsh çağıran bütün dosyalar (git grep "import gmsh").

YAP:
1. Kullanım haritası: hangi işlev gmsh'nin neyini kullanıyor (STEP okuma, yüzey ağı, Boole işlemi).
2. Seçenekler: (a) ticari lisans; (b) ayrı program olarak çalıştırma, dosyayla konuşma; (c) başka ağlayıcı (ör. Open
   CASCADE'in
   kendi ağı, lisansı uygun kütüphaneler). Her biri: iş yükü, ağ niteliği, risk, lisans metninden alıntı ve bağlantı.
3. (c) için kanıt: 10 geometride ağ niteliği, N ve RCS farkı gmsh ile karşılaştırılır. Veri üretiminde ağlayıcı değişirse
   eski
   modelle uyum bozulabilir; bunu ölç.
4. Lisans sahibine gönderilecek kısa teklif isteme metni ve avukata sorulacak 5 soru.
5. Karar çıkınca uygula. Hangi yol seçilirse seçilsin, ağlama çağrıları tek modülün arkasına alınmalı; bunu hemen
   yapabilirsin.

SINIR: hukuki sonuç yazma, seçenekleri anlat. Metni gönderme.

KANIT: seçilen yolda bütün geometri testleri geçer; bildirim dosyası güncel.

TESLİM: karşılaştırma, metinler, tek modüle alma; karardan sonra uygulama.
```

### I3 · Ürün lisansı ve sözleşmesi

```text
GÖREV I3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: I2. Metinleri avukat onaylar.

AMAÇ: Depoda lisans dosyası yok; müşteriye verilecek sözleşme yok. Avukatın işini kısaltacak taslaklar hazırla.

OKU: THIRD_PARTY_NOTICES.md, docs/research/MIMARI_LISANSLARI.md, docs/muhendislik/DOGRULAMA.md (geçerlilik sınırları),
docs/GUVENLIK.md, CONTRIBUTING.md (hâlâ "depo herkese açık" yazıyor; artık özel, düzelt).

YAP:
1. LICENSE taslağı: tüm hakları saklı, kaynak kapalı.
2. Son kullanıcı sözleşmesi maddeleri (taslak): kullanım hakkı, süre, kopya sınırı, tersine mühendislik, müşterinin verisi ve
   ürettiği modelin kime ait olduğu, bakım, sorumluluk sınırı, sonuçların tek başına karar dayanağı olmaması, ihracat,
   üçüncü taraf
   bileşenler.
3. Değerlendirme (deneme) sürümü için kısa sözleşme.
4. Açık sorular listesi: avukatın ve sahibin yanıtlaması gerekenler.
5. Kurucuda ve "Hakkında" ekranında metnin yeri; kabul adımı.

SINIR: bu bir hukuki görüş değildir; taslakların başında yazsın. Şirket adı ve kişi bilgisi yer tutucu olsun.

KANIT: üçüncü taraf listesindeki her zorunluluk sözleşmede ya da pakette karşılanmış (eşleme tablosu).

TESLİM: taslaklar, eşleme tablosu, soru listesi.
```

### I4 · İmzalı kurulum ve güncelleme

```text
GÖREV I4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: I1. Sertifikayı sahip alır.

AMAÇ: Windows'un uyarı vermediği kurucu ve veriyi bozmadan sürüm geçişi.

OKU: .github/workflows/desktop.yml, installer.iss, desktop/packaging/stage.py, backend/app/storage.py, docs/GUVENLIK.md
"Güncellemeler",
docs/muhendislik/CMP.md.

YAP:
1. Sertifika seçenekleri: bireysel ve kurumsal, bulut imza, GitHub Actions ile uyum, Türkiye'den alınabilirlik; güncel
   fiyat ve
   kaynak. İlk imzalardan sonra da uyarının bir süre çıkabileceğini araştır ve yaz.
2. İmzayı iş akışına ekle: gizli bilgi yoksa imzasız derler ve dosya adında belirtir. Anahtar kayıtlara düşmez.
3. Veri biçimi sürümü: kullanıcı klasöründe sürüm kaydı, ileri geçiş adımları, geçişten önce yedek, eski sürümün yeni veriyi
   açmayı reddetmesi.
4. Güncelleme denetimi: isteğe bağlı, varsayılan kapalı; yalnız sürüm bilgisi okur. Kendiliğinden kurmaz.

SINIR: özel anahtar depoya, sohbete ya da iş çıktısına girmez.

KANIT: 0.2.0 verisiyle dolu klasörden yeni sürüme geçiş testi; yarıda kesilen geçişin yedekten dönmesi; imza doğrulama adımı.

TESLİM: iş akışı, geçiş kodu, testler, sertifika önerisi ve sahibin adımları.
```

### I5 · Kapalı ağ kurulumu

```text
GÖREV I5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: I2, I4.

AMAÇ: İnternete hiç çıkmayan kurum ağında kurulum ve bakım.

OKU: docs/GUVENLIK.md "Çevrimdışı kurulum" (sınanmamış), desktop/crest_desktop/components.py (indirilen parçalar),
Dockerfile,
tools/rka, tools/security/lock.sh.

YAP:
1. Üç paket: Windows (işlemci), Windows + NVIDIA, Linux sunucu (konteyner). Her biri tek klasör: kurulum, parçalar, özet
   listesi, imza, belge.
2. Özetler kurulumdan önce denetlenir; eksik ya da değişmiş dosya reddedilir.
3. Uygulama ağ yokken beklemesin: dış erişim deneyen her yer bulunur ve kapatılabilir olur.
4. Parça başına lisans: NVIDIA kütüphanelerini dağıtma koşulları gibi açık noktaları listele.
5. Çevrimdışı güncelleme paketi ve geri dönüş yolu. Boyut ve taşıma ortamı için not.

SINIR: dağıtım hakkı belirsiz parçayı pakete koyma; müşterinin kendisinin ekleyeceği adım olarak yaz.

KANIT: ağ arayüzü kapalı temiz makinede üç paketin kurulumu, çözüm ve tahmin; dışarıya bağlantı denemesi sayısı sıfır
(ölçülmüş).
GPU paketi sahibin makinesinde.

TESLİM: paketleme betiği, testler, bilgi işlem için kurulum belgesi.
```

### I6 · Lisans anahtarı

```text
GÖREV I6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: I3.

AMAÇ: Süre ve özellik sınırı olan, internetsiz çalışan lisans dosyası.

OKU: backend/app/settings.py, main.py, audit.py, tools/release/, docs/GUVENLIK.md. Karar: amaç dürüst müşteriyi yönlendirmek,
kırılmaz koruma değil; aşırı koruma destek yükü doğurur.

YAP:
1. Dosya: müşteri, sürüm aralığı, bitiş, özellikler, en çok kullanıcı; Ed25519 imzalı. Programda yalnız açık anahtar.
2. Üretme aracı depodan ayrı, sahibin bilgisayarında çalışır; özel anahtarın saklanması ve kaybı için yönerge.
3. Davranış: bitişe 30 gün kala uyarı; bitince var olan veri okunur ve dışa alınır, yeni iş başlamaz; süren iş kesilmez.
4. Bilgisayar saati geri alınırsa basit denetim ve anlaşılır ileti. Donanıma kilitleme varsayılan kapalı.
5. Lisanssız açılış: süreli değerlendirme ya da yalnız örnek proje (sahibin seçimi).

SINIR: kendi şifrelemeni yazma, bakımlı kütüphane kullan. Lisans durumu dışarıya gönderilmez.

KANIT: süresi dolmuş, değiştirilmiş, yanlış sürüm ve saat oynatma testleri; süre biterken çalışan işin tamamlanması.

TESLİM: kod, araç, testler, müşteri ve sahip yönergeleri.
```

### I7 · Sızma testi

```text
GÖREV I7. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: G5. Testi dış firma yapar.

AMAÇ: Bağımsız güvenlik testi için hazırlık ve bulguların giderilmesi. Kapsam yalnız kendi ürünümüz ve kendi test
makinemizdir.

OKU: docs/GUVENLIK.md, SECURITY.md, .github/workflows/security.yml, backend/tests/test_security_*.

YAP (önce):
1. İç ön inceleme: dosya yükleme, yol geçişi, yetki, oturum, hedef tanımları, model dosyası, WebSocket, masaüstü-sunucu
   kanalı.
   Açık bulursan düzelt ve test ekle.
2. Firmaya kapsam belgesi: bileşenler, kurulum, test hesapları, kapsam dışı, zaman, rapor biçimi, yeniden test.
3. Ayrı test ortamı betiği: sahte veriyle; gerçek model ve veri yok.
4. Teklif karşılaştırma ölçütleri: elle test payı, rapor örneği, yetkinlik.

YAP (sonra): her bulguyu yinele, önemini değerlendir, düzelt, regresyon testi ekle; kabul edilen riskleri gerekçesiyle yaz.

SINIR: giderilmemiş açığın ayrıntısı depoya yazılmaz, sahibine ayrıca verilir. Başkasının sistemine hiçbir deneme yapılmaz.

KANIT: dış raporda açık kalan yüksek önemli bulgu yok; yeniden test sonucu.

TESLİM: ön inceleme düzeltmeleri, kapsam belgesi, sonra bulgu kapama tablosu.
```

### I8 · Kalite kayıtları

```text
GÖREV I8. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Onay alanlarını insan doldurur.

AMAÇ: Mühendislik belgeleri yazılı ama uygulanmış kayıt yok. Her sürümde az emekle doldurulan gerçek kayıtlara geçmek.

OKU: docs/muhendislik/PSQP.md, CMP.md, STP.md, STANDART_ESLEME.md ("açık" sütunu), tools/release/make_str.py, make_svd.py.

YAP:
1. En küçük yeterli set: sürüm başına test raporu, sürüm tanımı, bilinen sorunlar, inceleme kaydı, onay sayfası.
2. Tek komut: testleri koş, raporları üret, eksikleri listele, onaya hazır klasör oluştur. Makinenin dolduramayacağı
   yerler boş ve
   işaretli kalır.
3. İnceleme: bir insanın gerçekten bakması gereken değişiklikler (çözücü fiziği, güvenlik, veri biçimi) için kısa denetim
   listeleri. Yapay zekâ destekli geliştirme kaydı PSQP bölüm 8'e göre.
4. Göstergeler: açık hata sayısı, bulunma-kapanma süresi, atlanan test; git ve raporlardan kendiliğinden.
5. Dal koruması ve ikinci onaylayan için sahibin GitHub'da yapacağı adımlar.

SINIR: onay, imza ya da tarih uydurma. Standarda uygunluk ya da belge iddiası yazma; "hizalı, açıklar şunlar" yaz.

KANIT: bir sonraki sürüm bu komutla çıkar; boş bırakılan alanlar listede görünür.

TESLİM: komut, şablonlar, ilk sürümün kayıtları, sahibin adımları.
```

## J. Müşteri ve iş

Bu bölümde ajan hazırlar, sahip yürütür. Ajan kimseyle iletişime geçmez, başvuru göndermez, ücret vaat etmez.

### J1 · Gösterim akışı

```text
GÖREV J1. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: I1.

AMAÇ: Müşteri karşısında 10 dakikalık canlı gösterim ve her şey bozulursa yedek.

OKU: docs/KULLANIM_KILAVUZU.md, docs/IS_PAKETLERI.md bölüm 2, docs/muhendislik/DOGRULAMA.md. Uygulamayı çalıştırıp akışı
kendin dene.

YAP:
1. Akış: sorun (1 dk) → geometri ve ağ (1) → gerçek çözüm, küçük cisim (2) → tasarım sayfasında canlı tahmin (2) →
   optimizasyon ve
   çözücüyle doğrulanmış aday (3) → sınırlar ve sonraki adım (1). Her adımda tıklanacak yer, söylenecek cümle, beklenen
   ekran.
2. Hazırlık betiği: gereken bütün işler önceden çözülmüş bir veri klasörü; gösterimde yeni başlatılan iş 30 saniyeyi
   geçmesin.
3. Yedek: aynı akışın internetsiz ekran kaydı ya da görüntüleri.
4. Beklenen 15 zor soru ve dürüst kısa yanıtlar: doğruluk, ölçüm, malzeme, frekans, veri nerede kalır, neden ticari
   yazılım değil.
5. Söylenmeyecekler: yöntem ayrıntısı, kanıtlanmamış hız ve doğruluk iddiası, belge iddiası.

SINIR: kullanılan model tanıtım modeliyse (abupt) bunun satılacak model olmadığı sahibine hatırlatılır. Muhatabın adı
yazılmaz.

KANIT: akışın arka arkaya iki kez otomatik olarak tamamlanması; sahibin gerçek bilgisayarında bir prova.

TESLİM: tek sayfalık akış kâğıdı, hazırlık betiği, yedek, soru-yanıt.
```

### J2 · Veri hakkı

```text
GÖREV J2. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Metni sahip gönderir.

AMAÇ: TRUBA'da üretilen verinin ve onunla eğitilen modelin ticari üründe kullanılıp kullanılamayacağını yazılı öğrenmek.

OKU: docs/DATA_GENERATION.md, cluster/truba/README.md, D6 sicili varsa o. TRUBA'nın herkese açık kullanım ve ücret
sayfalarını
bulabiliyorsan oku ve bağlantı ver; erişemiyorsan "okunamadı" yaz.

YAP:
1. Ne üretildi: set adı, tarih aralığı, yaklaşık çekirdek-saat, hangi hesap türü (sahibine sor), hangi geometri kaynağı.
2. Kısa, açık ve dürüst soru metni: geçmiş üretim, bundan sonraki üretim, gerekirse ücretli kullanıma geçiş, teşekkür/atıf
   zorunluluğu. Ayrı ayrı yanıtlanabilir 4 soru.
3. Geometri hakları ayrı: PRIME türevleri (CC BY-SA 4.0) ve kendi İHA ailemiz.
4. Yanıt "hayır" ya da "ücretli" ise plan: uav2'yi ücretli yeniden üretmenin çekirdek-saati ve farklı sağlayıcılarda ücreti.
5. Yanıt gelene dek kural: bu veriyle eğitilen model satılmaz, yalnız iç deneme ve gösterim.

SINIR: proje ya da üniversite bağlantısı gibi bilmediğin şeyleri varsayma, boşluk bırak. Yöntem ayrıntısı yazma.

KANIT: gönderilmeye hazır metin; yeniden üretim maliyet tablosu.

TESLİM: metin, maliyet, D6 siciline işlenecek durum.
```

### J3 · Pilot tanımı

```text
GÖREV J3. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: J1. Görüşmeyi ve ücreti sahip yürütür.

AMAÇ: İlk ödeme yapan pilot için dar, ölçülebilir ve bitirilebilir bir iş tanımı.

OKU: docs/IS_PAKETLERI.md, DOGRULAMA.md "Geçerlilik sınırları", A4 kartı ve C1 raporu (varsa).

YAP:
1. Müşteriye 12 soru: karar verdikleri problem, bugün nasıl çözüyorlar, geometri türü, frekans, doğruluk beklentisi, gizlilik
   düzeyi, ağ kısıtı, kabulü kim verir.
2. İki pilot seçeneği: (a) yalnız analiz ve doğrulama, (b) müşterinin gizli olmayan ailesinde veri + model + optimizasyon.
   Her biri:
   girdiler, teslimler, süre, müşterinin yapacakları, kapsam dışı.
3. Kabul ölçütü ölçülebilir: hangi cisimlerde, hangi ölçüyle, kimin referansına göre. Modelin ölçütü B3 bandıyla
   ilişkilendirilir.
4. Bizim maliyetimiz: çözüm, GPU, emek günü; fiyat kararına temel olacak tablo.
5. Durma koşulları ve pilot sonrası yol.

SINIR: bugünkü üründe olmayan yeteneği söz verme; varsayımları işaretle. Gizlilik dereceli veri kabul etme yolu tanımlı
değilse
yazma.

KANIT: tanımdaki her teslimin bugünkü bir paketle eşleştiği tablo; eşleşmeyen varsa risk olarak yazılı.

TESLİM: soru listesi, iki sayfalık pilot taslağı, iç maliyet tablosu (ayrı dosya, müşteriye gitmez).
```

### J4 · Destek başvurusu

```text
GÖREV J4. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Başvuruyu sahip yapar.

AMAÇ: Girişim ve Ar-Ge desteklerinden uygun olanı seçmek ve başvuru metnini hazırlamak. Şirket kurulmadan ÖNCE yapılır, çünkü
bazı destekler yeni kurulacak şirkete verilir.

YAP:
1. Güncel çağrıları kurumun kendi sayfasından bul (BiGG, 1507 ve benzerleri). Haber ve danışman siteleri yalnız ipucudur. Her
   destek: tutar, hisse ya da hibe, ortaklık ve eğitim koşulu, şirket kurma koşulu, takvim, ödeme biçimi, kaynak
   bağlantısı ve
   okuma tarihi. Doğrulanamayanı işaretle.
2. Sahibe uygunluk soruları (kişisel bilgiyi sohbete yazmadan, evet/hayır).
3. Önerilen sıra ve takvim: hangi başvuru diğerini engeller?
4. Metin taslağı: sorun, çözüm, yenilik, pazar, ekip, iş paketleri (IS_PAKETLERI.md'den seçilmiş), bütçe, riskler. Her iddia
   ölçüme ya da kaynağa bağlı.
5. Başvuruda fikri korumak için hangi yöntem ayrıntılarının yazılmaması gerektiği.

SINIR: "ilk", "tek", "en iyi" gibi kanıtsız sözler yok. Bütçede uydurma fiyat yok.

KANIT: her koşulun yanında resmi kaynak; taslakta kanıtsız sayı yok (kendin tara).

TESLİM: karşılaştırma tablosu, takvim, taslak, sahibin toplayacağı belgeler.
```

### J5 · Hukuk

```text
GÖREV J5. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: J3. Görüşü avukat verir.

AMAÇ: Avukatla ilk görüşmeyi kısa ve verimli yapacak dosya.

OKU: THIRD_PARTY_NOTICES.md, docs/research/MIMARI_LISANSLARI.md, I2 ve I3 çıktıları, J2 yanıtı, D6 sicili.

YAP:
1. Konu listesi, önem sırasıyla: kodun hakları (kim yazdı, üniversite ya da işveren bağı var mı, ortağın payı, yapay zekâ
   destekli geliştirme), şirkete devir, üçüncü taraf lisansları, veri ve geometri hakları, ihracat denetimi, gizlilik,
   müşteri
   verisi, sorumluluk.
2. Her konu: bildiğimiz olgular, bilmediklerimiz, avukata tek cümlelik soru, ilgili belge.
3. Depo geçmişinden olgular: dış kaynaklı kod uyarlamaları (dosya başlıkları), bağımlılık listesi. Kişi adlarını listeleme.
4. İhracat için teknik özet: ürün ne yapar, ne yapmaz; sınıflandırma kararı verme.
5. Görüşmeden sonra kararları yapılacak işlere çevir.

SINIR: hukuki yorum yapma, yasa maddesi uydurma; kaynak okuduysan bağlantı ver. Dosyada gizli bilgi varsa depoya koyma.

KANIT: her sorunun yanında dayandığı belge ya da olgu.

TESLİM: en çok 4 sayfalık dosya, soru listesi.
```

### J6 · Destek ve bakım

```text
GÖREV J6. Önce docs/AJAN_GOREVLERI.md "Ortak kurallar" bölümünü oku. Önce: J3.

AMAÇ: Küçük bir ekibin taşıyabileceği destek düzeni; kapalı ağdaki müşteri dahil.

OKU: SECURITY.md, CHANGELOG.md, docs/muhendislik/PSQP.md bölüm 9, I1'in tanı dosyası, I4 güncelleme yolu.

YAP:
1. Hata bildirme: uygulamadan tanı paketi (geometri, sonuç, anahtar ve kişisel yol içermez; kullanıcı göndermeden önce
   içeriğini
   görür). Kapalı ağda dosyayla taşınır.
2. Önem düzeyleri ve gerçekçi yanıt süreleri. Yanlış sayısal sonuç en yüksek düzeydir: etkilenen sürümler, bildirme,
   düzeltme.
3. Sürüm takvimi, desteklenen sürüm sayısı, veri biçimi uyumu, ürün sonu bildirimi.
4. Eğitim: yarım günlük içerik; G2 örneği üstünde alıştırmalar ve yanıtları.
5. Bilgi tabanı: ilk 20 sorun, kılavuz bölüm 12'den.
6. Tek kişilik ekipte yokluk planı.

SINIR: tutulamayacak yanıt süresi yazma; süreleri sahibine onaylat.

KANIT: kasıtlı üç hatanın yalnız tanı paketine bakılarak teşhis edilmesi; paketin gizli bilgi taramasından temiz çıkması
(test).

TESLİM: tanı paketi kodu, destek belgesi taslağı, eğitim dosyası.
```
