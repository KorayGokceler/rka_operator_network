> **Araştırma notu, bağlayıcı değil.** 2026-12-17 tarihli çalışma kaydıdır; ürünün bugünkü davranışı için
> [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md) ve [muhendislik/](../muhendislik/README.md) belgelerine bakın.

# Surrogate araştırması: bu problem için hangi sinir operatörü?

Bu belge üç şey içeriyor. Literatür taraması, bizim probleme uygulanan karşılaştırmalı analiz, ve **TRUBA/Colab'da
koşulacak deney protokolü** (§5). Kod tarafında karşılığı `surrogate/rka_surrogate/backbones.py`,
`surrogate/rka_surrogate/sweep.py`, `surrogate/configs/sweeps/arch_v1.yaml` ve `cluster/truba/submit_sweep.sh`.
Kararlar, ölçüm geldikçe §6'daki tabloya işlenecek.

## 1. Problemi belirleyen özellikler

| Özellik | Sonucu |
|---|---|
| Çıktı yüzey akımı J(r; k̂ᵢ, ê, k); RKA'yı sabit uzak-alan integrali veriyor (`farfield.py`) | Operatör **yüzey nokta bulutu / mesh** üzerinde çalışmalı; ızgara tabanlı FNO doğrudan uymuyor. |
| Tasarım başına 9 frekans × 362 uyarım; geometri aynı kalıyor | Gövde (trunk) tasarım×frekans başına **bir kez**, uyarım başı (head) hafif olmalı. Bu DeepONet ya da "query decoder" ayrışması. |
| N = 66 513 RWG; ilerisi 10⁵–10⁶ | Karesel dikkat yok. Lineer, dilim (slice) ya da çapa (anchor) tabanlı karıştırıcı gerekiyor; ayrıca token azaltma ve enterpolasyon (mevcut). |
| kL ≈ 100–150, akım λ ölçeğinde salınıyor | Faz çıkarımı (`e^{-jk k̂·r}`) ve PO kalıntısı (mevcut). Ağ kalan **zarf** düzeltmesini öğreniyor. |
| Etkileşim fiziği: aydınlık bölge, gölge sınırı, kenar kırınımı, sürünen dalga, çoklu yansıma | (a) Yerel geometri (kenar, eğrilik) önemli, yani yerel mesaj geçişi gerekiyor. (b) **Uyarıma bağlı uzak bağlaşım** var ("A bölgesi aydınlanınca B'ye ne gider"). Mevcut head ise her token'ı yalnız kendi gömme vektörü ve yerel geliş bilgisiyle düzeltiyor, uyarım başına tokenlar arası bilgi alışverişi yapmıyor. |
| PoC verisi az: 200 eğitim tasarımı | Parametre verimliliği ve fiziksel önyargı (PO tabanı, kütle-ağırlıklı quadrature, göreli konum) ölçekten daha önemli. |
| Etiket gürültüsü: GMRES tol 1e-3 | Kürede çözücü kendisi ≈ 0.2 dB fark veriyor (PLAN.md, 1M test). Yaklaşık 0.2–0.3 dB'nin altındaki surrogate farkları anlamsız. |

## 2. Literatür (2024–2026, bizim problemle ilgili olanlar)

| Yöntem | Fikir | Ölçek / sonuç | Bizim için |
|---|---|---|---|
| **Transolver** (Wu+ ICML 2024), **Transolver++** (Luo+ ICML 2025) | Noktalar M "fiziksel duruma" (slice) yumuşak atanıyor, dikkat slice'lar arasında yapılıyor. ++ sürümünde token başına uyarlanır sıcaklık ve 1M+ nokta var. | Araba/uçak yüzey basıncında SOTA'ya yakın; ++ ile 1.2M nokta tek GPU'da. [arXiv 2502.02414](https://arxiv.org/abs/2502.02414) | Aydınlık/gölge/kenar gibi bölge sınıflarını slice'larla doğal biçimde gruplayabilir. **Uygulandı** (`transolver`). |
| **AB-UPT** (Alkin+ 2025, TMLR) | Çapa (anchor) tokenları gizli fizik durumunu taşıyor, tüm sorgu noktaları çapalara cross-attention yapıyor; 3-B RoPE; CAD'den doğrudan çıkarım. | CarBench'te en iyi (rel. L2 0.136; TransolverLarge 0.146, Transolver++ 0.157). 33k–150M hücre. [arXiv 2502.09692](https://arxiv.org/abs/2502.09692), [CarBench 2512.07847](https://arxiv.org/abs/2512.07847) | En güçlü genel aday. RoPE skorları x_i − x_j'ye bağlıyor, bu da Green fonksiyonu benzeri bağlaşım. **Uygulandı** (`anchor`). |
| **Transolver-3** (2026) | Transolver++ ölçek optimizasyonları | 160M hücre. [arXiv 2602.04940](https://arxiv.org/abs/2602.04940) | Ölçek sorunu çıkarsa bakılacak. Şu an N=66k için gerek yok. |
| **Erwin** (Zhdanov+ ICML 2025) | Ball-tree hiyerarşik yerel dikkat, kaba/ince geçişler | Lineer karmaşıklık; kozmoloji, MD, akışkan. [arXiv 2502.17019](https://arxiv.org/abs/2502.17019) | Çok ölçekli (λ altı ile gövde boyu) yapı için ilginç. Aday listesinde, sonraki tur. |
| **GINO** (Li+ 2023) | GNO kodlayıcı, gizli ızgarada FNO, GNO çözücü | AB-UPT makalesinde Transolver/UPT'nin gerisinde | Gizli ızgara salınımlı yüzey akımı için verimsiz; önceliği düşük. |
| **U-PINet** (2025) | PEC yüzey akımı için hiyerarşik ağ + GNN yakın-alan bağlaşımı + EFIE kalıntı kaybı; RKA radyasyon integralinden | 7 kanonik/karmaşık hedef, bistatik. [arXiv 2508.03774](https://arxiv.org/abs/2508.03774) | Bizim mimariye en yakın EM çalışması (akım → integral → RKA). EFIE kalıntısı "fizik-kalıntı güveni" maddesine bağlanıyor, o madde şimdilik bekletiliyor. |
| **GTC-3DEM / PdEgatSCL** (2025) | Kenar-özellikli graph attention ile 3-B PEC yüzey akımı; fizik (alan integral operatörü) ve veri birlikte | Uçak/füze biçimli hedeflere aktarım. [ResearchGate](https://www.researchgate.net/publication/395174268) | Kenar (RWG) özellikli yerel GNN bizim `LocalMessagePassing` ile aynı aile. |
| **BEMFormer** (2026) | Saçılma BEM sistemleri için öğrenilmiş Krylov arama yönleri (GMRES hızlandırma) | 49k sistemlik EM test kümesi. [arXiv 2611.28499](https://arxiv.org/abs/2611.28499) | Surrogate değil, çözücü hızlandırma. `export_guess` (MLFMA sıcak başlangıç) ile birlikte ileride. |
| Neural Preconditioning Operator, Fast meta-solvers (DeepONet önkoşul) | Öğrenilmiş önkoşul | SPD / hacimsel Helmholtz | Doğrudan uymuyor, yalnız not. |
| **Fast angular sweep monostatic RCS via MOR** (Naranjo, de la Rubia 2026) | Açı taramasında indirgenmiş model: akımlar açıyla düşük boyutlu bir altuzayda | [arXiv 2610.10917](https://arxiv.org/pdf/2610.10917) | Klasik rakip/tamamlayıcı: tasarım başına açı-ROM. Bizim head'in açıya göre düzgün olması gerektiğini destekliyor. |
| GINO + öğrenilebilir aktivasyon, 3-B PEC EFIE (2025) | Nokta bulutu, MoM verisi (sferoid, prizma, kesik koni) | [ResearchGate](https://www.researchgate.net/publication/395816355) | Basit kanonik şekiller; uçak ölçeğinde gösterim yok. |
| WBRCS-Net (Appl. Sci. 2026), dalga-fazı kısıtlı NN (BIT 2026) | Geniş bant/geniş açı MoM akımı öğrenme; faz kısıtı | [doi 10.3390/app16052518](https://doi.org/10.3390/app16052518) | Faz bilgisini mimariye koymak (bizde faz çıkarımı + aşağıdaki zenginleştirme) ortak tema. |

Ek not: herkese açık standart bir "uçak RKA'sı için sinir operatörü" kıyaslaması bulunamadı; alan, kendi MoM/MLFMA veri
kümeleriyle çalışıyor (bizim mini benchmark bu boşluğu yerelde dolduruyor, §4b).

Kısa özet: genel mesh-surrogate kıyaslamalarında (CarBench) **AB-UPT ≥ Transolver ≈ Transolver++ > GINO/PointNet**
sıralaması var. EM'e özel çalışmalar ise **PO/fizik tabanı + yerel GNN + integral katman** reçetesinde birleşiyor. Bizim
faz-0 modeli zaten ikinci reçeteyi izliyor. Açık soru, küresel karıştırıcının hangisi olacağı ve head'in uyarıma bağlı
küresel bağlaşıma ihtiyacı olup olmadığı.

### 2b. Salınımlı dalga alanları ve sıralama metriği (ikinci tarama)

Bu taramadaki rakamlar makale özetlerinden alındı; tam metinler doğrulanmadı.

* **Düzlem dalga × öğrenilmiş genlik.**
  * PWNN: yönleri öğrenilen PWPUM, sabit yönlerden çok daha iyi. [arXiv 2012.13870](https://arxiv.org/abs/2012.13870)
  * NAP-Wave (2026): sinirsel genlik × tam düzlem dalga, lineer katsayılar kapalı formda; heterojen ortamlarda ~%5–10
    göreli L2. [arXiv 2611.19603](https://arxiv.org/abs/2611.19603)
  * PE-PINN (2026): öğrenilir zarf × bilinen taşıyıcı; düz PINN'in başarısız olduğu >20 λ alanlarda çalışıyor.
    [arXiv 2603.02231](https://arxiv.org/abs/2603.02231)
  * Klasik CEM'de faz-çıkarımlı tabanlar (PEBF/APEx): içbükey ve kavite bölgelerinde **birden fazla faz** gerekiyor.
    [Burkholder](https://www.cscamm.umd.edu/programs/hfw05/burkholder_hfw05.pdf)
  * Sonuç: H5'i destekliyor. `enrich_waves`, PO/gelen faz terimini sabit tutup ek dalgalar ekleyecek biçimde tasarlandı.
* **Frekans aktarımı:** APEX (2026), genliğin frekanslar arası aktarıldığını, fazın ise aktarılmadığını gösteriyor;
  log-genlik + sin/cos faz kodlaması öneriyor. [arXiv 2605.26732](https://arxiv.org/abs/2605.26732)
* **U-PINet ablasyonları:**
  * EFIE kalıntı kaybı çıkarılınca RCS RMSE 2.65 → 3.45 dB oluyor.
  * Uzak alan hiyerarşisi çıkarılınca RCS hatası 2.95 → 3.76 dB oluyor, akım hatası ise aynı kalıyor. Yani kayıplar uzak
    alan üzerinden kurulmalı; bizde `sigma`/`F` kayıpları zaten böyle.
  * Elektriksel boyutu bizimkinden çok küçük (uçak 0.5–2 GHz).
* **Sıralama metriği:** Offline MBO (ICLR 2025), ikili/listeli sıralama kayıplarının MSE'ye göre Spearman'ı iyileştirdiğini
  gösteriyor. [PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/768c19273e20fa09147885d03da7550f-Paper-Conference.pdf)
  Bu nedenle `loss.rank` eklendi.
* **Simetri artırması:** fotonik yapılarda ~10× veri verimliliği bildiriliyor. [arXiv 2607.12810](https://arxiv.org/abs/2607.12810)
  Bizdeki karşılığı `mirror_augment`.
* **Boşluk:** kL ≈ 100–150'de parametrik tasarım ailesi üzerinde monostatik akım/RKA surrogate'i yayınlanmamış. Bizim
  ayar yayınlanmış en ileri noktanın ötesinde.

## 3. Hipotezler

* **H1 (karıştırıcı):** AB-UPT çapa dikkati + RoPE, Galerkin lineer dikkatten daha iyi. Gerekçe: softmax dikkat
  seçici; RoPE ile göreli konuma duyarlı. ELU+1 lineer dikkat düşük rank ve konuma kör.
  *Ölçüt:* `anchor` vs `galerkin` val RMS dB ≥ 0.3 dB iyileşme.
* **H2 (slice):** Transolver slice'ları aydınlık/gölge/kenar sınıflarını gruplar ve `galerkin`'den iyidir, ama
  `anchor` kadar değil (CarBench sırası).
* **H3 (uyarıma bağlı bağlaşım, `head_mix`):** Head'e uyarım başına slice-dikkat eklemek, özellikle gölge bölgesi ve
  çoklu yansımalı açılarda (burun sektörü) hatayı düşürür. *Ölçüt:* sektör hatası ve RMS dB'de iyileşme. Maliyet:
  çıkarım ms/uyarım artar, bu tabloda görünüyor.
* **H4 (ablasyon):** `anchor_norope` RoPE'un katkısını, `anchor_nomp` yerel mesaj geçişinin hâlâ gerekli olup
  olmadığını ölçer.

* **H5 (düzlem-dalga zenginleştirmeli çözücü, `model.enrich`):** Faz çıkarımı yalnız gelen dalganın fazını
  (e^{-jk k̂ᵢ·r}) siler. Gölge bölgesindeki sürünen dalgalar, yansıyan ve kırınan dalgalar başka yönlerde ilerler; zarf
  bu yüzden λ ölçeğinde salınır. Gerçek problemde (T=2048, N=66k, 15 GHz) bir dalga boyuna yalnız ~3 token düşüyor,
  bu da salınan zarfı temsil etmeye yetmeyebilir. Çare: her token, genliğin yanında yerel teğetsel bir dalga vektörü
  g_j de tahmin eder. Token→RWG enterpolasyonu `w_nj J_j e^{-jk g_j·(c_n−x_j)}` olur; Helmholtz FEM'deki "partition of
  unity + plane-wave enrichment" fikri. g = 0 ise eski çözücüyle birebir aynıdır (sıfır başlangıç).
  *Ölçüt:* önce oracle testi (§4c), yani en iyi g ile temsil hatası. Fark varsa eğitimde `enrich` varyantı.

## 4. Uygulananlar (dal: `surrogate/backbones`)

* `model.backbone: galerkin | transolver | anchor`. Varsayılan `galerkin`, yani eski davranış ve eski checkpoint'ler
  aynen çalışır.
  * `SliceAttention` (Transolver++): token başına uyarlanır sıcaklık; slice tokenları **kütle-ağırlıklı**
    (Σ wᵢ sᵢₘ vᵢ / Σ wᵢ sᵢₘ). Örnekleme yoğunluğundan bağımsızlığı test var: her token'ı iki yarım-ağırlıklı kopyaya
    bölmek çıktıyı değiştirmiyor.
  * `AnchorAttention` (AB-UPT): çapalar tokenların FPS alt kümesi; logit'e log(Voronoi kütlesi) ekleniyor, yani
    mesh'ten bağımsız quadrature. Opsiyonel 3-B RoPE: skor yalnız x_i − x_j'ye bağlı (testli). `n_anchors ≥ T` ise
    tam softmax dikkat.
  * `local_mp`: her küresel bloktan sonra yerel mesaj geçişi (kapatılabilir).
* `model.head_mix_layers > 0`: head'de **uyarım başına** tokenlar arası slice-dikkat. Uyarımlar birbirinden bağımsız
  işlendiği için `exc_chunk` sonucu değiştirmiyor.
* Tüm varyantlarda head'in son katmanı sıfırla başlatılıyor, yani eğitimsiz model = PO tabanı (testli). Gradient
  checkpointing sonucu değiştirmiyor (testli).
* `python -m rka_surrogate.sweep`: aynı veri ve bütçeyle tüm varyantları eğitip val/test/ood üzerinde değerlendiriyor
  ve tek bir tablo yazıyor (`results.md`). Yeniden başlatılabilir: biten koşuyu atlıyor, yarım kalanı `last.ckpt`'den
  sürdürüyor.

### 4b. CPU mini benchmark (dal: `surrogate/minibench`)

`python -m rka_py.datagen.minibench --out data/minibench`: stand-in uçak morfu, 10 mm mesh, N = 2922 RWG,
2.0/2.5/3.0 GHz, 182 uyarım (θ=90°, φ 2° adımlı × 2 polarizasyon), yoğun MoM LU. 220 tasarım (160 eğitim / 20 val /
20 test / 20 ood) 4 çekirdekte ~30 dakika sürüyor. 2–3 GHz'in oranı 10–15 GHz ile aynı (1.5), yani bant genişliği
PRIME ile aynı. Mini benchmark mutlak dB değerleri için değil, **mimarileri sıralamak** için.

Token bütçesi oracle'a göre seçildi (§4c): T = 64 (T/N = 0.02) mini'de 3 GHz'de 1.7 dB taban veriyor. Bu, PRIME'ın
15 GHz'de T = 2048 ile gördüğü tabanla (1.8 dB) aynı rejim. İlk sürümdeki T = 1024 tabansızdı ve decoder sorusunu hiç
test etmiyordu.

### 4c. Token oracle: sabit enterpolasyonun koyduğu taban

`python -m rka_surrogate.tools.token_study result.h5 --budgets ...`: solver'ın gerçek akımı (faz çıkarılmış zarf)
T token'a en küçük kareler ile izdüşürülüyor, sabit enterpolasyonla tüm RWG'lere geri dağıtılıyor ve tam uzak-alan
integralinden σ hesaplanıyor. Çıkan hata, **mükemmel bir ağın bile** bu token + enterpolasyon tasarımıyla
aşamayacağı tabandır. 10 uyarım (θ=90°, φ = 0/45/90/135/180°, iki polarizasyon), eş-kutup σ RMS dB:

| Geometri | f | N | T=64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PRIME tabanı (2 mm), MLFMA | 10 GHz | 66 474 | | | | | | 0.47 | 0.22 | 0.10 | 0.04 |
| PRIME tabanı (2 mm), MLFMA | 15 GHz | 66 474 | | | | | | **1.78** | 0.69 | 0.31 | 0.05 |
| mini d000000, MoM | 3 GHz | 2 922 | **1.73** | 0.54 | 0.23 | 0.07 | 0.01 | | | | |

(Küre, ka ≈ 6.3, N = 7680: T/N = 0.01 → 0.38 dB, 0.02 → 0.14, 0.06 → 0.02, 0.25 → 0.00.)

Sonuçlar:
* **Varsayılan T = 2048, bandın üst ucunda hedefin üstünde bir taban koyuyor** (15 GHz'de 1.8 dB; hedef sektörde
  ≤ 1 dB). Ağ ne kadar iyi olursa olsun arch_v1'in T=2048 varyantları burada takılacak. Taban frekansla hızla büyüyor
  (token başına düşen dalga boyu² sayısı), 10 GHz'de 0.47 dB.
* Katsayı düzeyindeki hata çok daha büyük: T=2048'de %24 (uzak alanda büyük ölçüde sönen, yerel ve hızlı değişen
  bileşenler). `coef` kaybı karesel L2 olduğu için erişilemeyen kısım yalnız sabit bir taban (~0.06) ekliyor, gradyanı
  saptırmıyor. Ama eğitim eğrisinde `train/coef` interp modellerde bu tabanın altına inemez; xattn'da bu taban yok.
* Alt-örnekleme (uzak alanı yalnız token RWG'lerinden hesaplamak) 3–8 dB; kullanılamaz. Uzak alan her zaman tam
  mesh'te hesaplanmalı (şu anki tasarım).
* İki çıkış yolu var: token sayısını artırmak (T=8192'de 0.31 dB) ya da decoder'ı öğrenmek (§4d). İkisi de arch_v1'de
  (`anchor_T8192`, `anchor_Tall`, `anchor_xattn`) ve mini benchmark'ta (`anchor_T256`, `anchor_Tall`,
  `anchor_xattn`) karşılaştırılıyor.
* Düzlem-dalga zenginleştirmeli decoder (`enrich_waves`): kürede hiçbir token ek dalga seçmedi (pürüzsüz zarf).
  PRIME'da oracle'ı çok yavaş (token başına Python döngüsü); ölçülmedi.

### 4d. Öğrenilen decoder: `model.decoder: xattn` (dal: `surrogate/xattn-decoder`)

Sabit decoder (token → RWG ters-mesafe enterpolasyonu) modelin doğruluğuna bir taban koyar: T token ile en iyi
token değerleri bile enterpolasyondan sonra tam akımı veremez (§4c oracle). GNOT / AB-UPT'deki
encoder–processor–decoder ayrımıyla bu taban kaldırılıyor:

```
trunk (T token, değişmedi)                                   tasarım×frekans başına bir kez
u_n  = LocalCrossAttn( q = Enc(RWG n'nin kendi özellikleri),  k/v = en yakın interp_k token
                       + göreli geometri (c_n − x_j)/aralık, |·|, n_n·n_j ;  log w_nj ön-bilgi )      N × dec_dim
uyarım başına (uzak-alan parça döngüsü içinde, checkpoint'li)
dJ~_n = MLP( FiLM(u_n; uyarım) ⊕ RWG n'de geliş özellikleri )
I~_n  = ν_n · [ J~_PO(n_n)  +  Σ_j w_nj dJ~_tok,j  +  dJ~_n ]
```

* Sorgu gömmesi token'larla **aynı** giriş kodlayıcısını kullanıyor; RWG n, token olsaydı alacağı ilk gömmeyi alıyor.
* PO artık her RWG'de hesaplanıyor (enterpolasyon yok). Bu yüzden eğitimsiz xattn modeli **tam solver mesh'inde
  kolokasyon PO'ya** eşit (testli). Sweep'teki `po_fine` satırı bu tabanı, `po` satırı ise T=2048 enterpole PO'yu
  verir; aradaki fark tek başına enterpolasyonun PO'da kaybettirdiği doğruluktur.
* Maliyet O(N·K): dikkat yalnız en yakın K token'a. Uyarım başı iş her RWG'de küçük bir MLP (varsayılan 64 genişlik).
  Hem çapraz dikkat (`dec_chunk`) hem MLP parçalı; `grad_checkpoint` ile geri yayılımda yeniden hesaplanıyor (testli:
  sonuç ve gradyan değişmiyor). `predict_coefficients` ileri geçişle aynı katsayıları veriyor (testli).
* Veri: `data.fine_features` her RWG'nin statik özelliklerini taşıyor (66k × 21 float ≈ 5.6 MB/tasarım). `decoder:
  xattn` seçilince eğitim, sweep ve çıkarım bunu kendiliğinden açıyor; eski önbellek dosyası bu alanı içermiyorsa
  yeniden üretiliyor.
* Sweep varyantları: `anchor_xattn`, `galerkin_xattn` (interp_k 8) ve `po_fine`. Karşılaştırılacaklar: `anchor`
  (aynı T, sabit decoder), `anchor_T8192` / `anchor_Tall` (daha çok token). Sorulan soru: doğruluk için token sayısını mı
  artırmalı, yoksa decoder'ı mı öğrenmeli; hangisi daha ucuz?

### 4e. AB-UPT sorgu decoder'ı (`model.decoder: query`) (dal: `surrogate/abupt`)

**Neden.** İki mevcut decoder'ın ikisi de akım hedefinde takılıyor:
* `interp` (varsayılan): ağ yalnız T token'da akım tahmin ediyor, tüm RWG'lere sabit ters-mesafe enterpolasyonuyla
  (en yakın 4 token) dağıtıyor. §4c oracle'ı bunun tabanını veriyor: T = 2048'de **%24 akım rel-L2**, mükemmel token
  değerleriyle bile. λ/2 ölçeğindeki girişim saçakları token aralığından ince olduğu için temsil edilemiyor.
* `xattn` (§4d) tabanı kaldırıyor ama pahalı: per-RWG MLP her adımda **tüm 66.5k RWG'de ve 32 uyarımın hepsinde**
  çalışıyor. A100'de adım süresi ~9 kat uzuyor (3.0 s'ye karşı 0.33 s). Bu, sunum bütçesinde (40k adım) kullanılamaz.

**AB-UPT ne yapıyor** (Alkin vd. 2025; resmî kod Emmi-AI/anchored-branched-universal-physics-transformers):
* Eğitimde her adımda 8M yüzey noktasından **rastgele 16k "anchor"** seçiliyor. Kayıp noktasal, yalnız bu noktalarda.
* Çıkarımda **tüm noktalar sorgu (query)**. Her sorgu anchor token'larla **aynı ağırlıklarla** her bloktan geçiyor,
  ama yalnız anchor'lara dikkat ediyor, birbirine hiç etmiyor. Bu yüzden sorgular parça parça (chunk) işlenebiliyor;
  parça boyu sonucu değiştirmiyor.
* Sonuç: eğitim maliyeti çıktı çözünürlüğünden bağımsız, çıkarımda ise her nokta kendi değerini alıyor (enterpolasyon yok).

**Bizdeki uyarlama** (kontrat: `abupt_contract.md`):
```
trunk (T token = AB-UPT anchor'ları, önbellekli FPS alt kümesi; değişmedi)          tasarım×frekans başına bir kez
sorgu q = bir RWG (kendi statik özellikleri, rwg_feat; token'larla aynı giriş kodlayıcısı)
her trunk bloğunda, token'larla AYNI parametrelerle:
    dikkat : q → o bloğun anchor token'ları (AnchorAttention; aynı RoPE, aynı anchor log-kütle ön-bilgisi)
    FFN    : aynı FFN + aynı FiLM(kL)
    yerel MP (model.local_mp): RWG q'nun en yakın interp_k TOKEN'ından q'ya mesaj, aynı LocalMessagePassing ağırlıkları
son norm → token'larla AYNI uyarım başlığı, q'nun kendi normali ve konumunda (geliş özellikleri + PO)
I_q = ν_q · J~_q · exp(−j k k̂·c_q)          (po_residual: q'da PO eklenir; enterpolasyon yok)
```
* Eğitim: öğe başına `data.n_query` (varsayılan 4096) rastgele RWG, her `__getitem__`'de yeniden çekiliyor
  (`q_idx`, `q_feat`, `q_coef_re/im`). Akım kaybı bu sorgularda noktasal, ölçeği bugünkü `coef` terimiyle aynı.
  İsteğe bağlı `loss.coef_tok`: aynı kayıp token RWG'lerinde de (token'lar da RWG).
* Değerlendirme / çıkarım: `q_idx` yok → **tüm N RWG sorgu**, `model.query_chunk` (varsayılan 8192) parçalarıyla.
  `val/coef_rel` tam N RWG üzerinden ölçülüyor; interp varyantlarıyla doğrudan karşılaştırılabilir.
* Yalnız `model.backbone: anchor` ile çalışıyor (başka backbone'da ValueError).
* `decoder: query` seçilince `data.fine_features` kendiliğinden açılıyor (çıkarım tüm RWG özelliklerini taşır, xattn
  gibi). Çıkarım tarafı (`inference.needs_fine_features` / `inference_data_cfg`): `evaluate`, `export_guess`, Demo
  sekmesi ve `gpu_profile` eski bir config'te bu alan kapalı olsa bile açıyor ve hiçbir zaman `q_*` anahtarı
  göndermiyor.

**Eğitim ile çıkarım arasındaki uzak-alan farkı (risk).**
* Eğitimde σ / F / sektör kayıpları uzak alanı **token akımlarının enterpolasyonundan** hesaplıyor (bugünkü kod yolu).
  Sorgu yolu yalnız noktasal akım kaybıyla denetleniyor.
* Çıkarımda `model.query_farfield: true` (varsayılan) ise uzak alan **tüm RWG'lerdeki sorgu akımlarından** hesaplanıyor.
* Yani σ'yı veren yol eğitimde hiç doğrudan σ kaybı görmüyor. Sorgu akımları iyiyse σ da iyi olmalı (σ akımın
  doğrusal integrali), ama küçük ve sistematik akım hataları uzak alanda toplanabilir. Ayrıca token yolu ile sorgu yolu
  arasında kayma olabilir.
* Bu ölçülmeden karar verilmemeli: aynı checkpoint `model.query_farfield: false` (enterpolasyon yolu) ile de
  değerlendirilip val RMS dB'leri karşılaştırılacak. Sorgu yolu kötüyse çıkarımda uzak alan enterpolasyondan alınır,
  akım ise sorgulardan.

**Ölçülenler / henüz ölçülmeyenler.**
* Şimdilik yalnız CPU birim testleri var, doğruluk ölçümü yok. Testler: çıkarım batch'lerinde `rwg_feat` var, `q_*`
  yok; eğitimsiz küçük bir sorgu modeliyle `export_guess` ve Demo sekmesi sonlu akım ve σ veriyor (`test_infer_query.py`,
  `test_demo_query.py`). Sorgu parça boyunun sonucu değiştirmemesi model testlerinde.
* **CPU ölçümü** (`gpu_profile`, 4 iş parçacığı, fp32, N≈16k, T=4096, Q=4096, B=1, E=8, dim 128, 256 çapa):
  eğitim adımı interp 9,35 s / query 9,73 s (+%4); 32 uyarımlık çıkarım interp 2,27 s / query 7,81 s (×3,4, çünkü
  baş tüm RWG'lerde × her uyarım çalışıyor). GPU oranı farklı olabilir.
* **GPU sonucu henüz yok.** Adım süresi (hedef: interp'e yakın, xattn'ın çok altında), tepe bellek, `val/coef_rel`
  (hedef: %24 oracle tabanının altı), σ RMS dB ve yukarıdaki uzak-alan farkı **ölçülecek**. Bunlar gelince §6'ya yazılacak.
* Adım süresi tek GPU'da şöyle ölçülür:
  `python -m rka_surrogate.tools.gpu_profile --N 66000 --T 4096 --E 32 --decoder query --n-query 4096`
  (aynı komut `--decoder interp` ve `--decoder xattn` ile karşılaştırma için).

**Kullanım.**
* UI: "Model eğitimi" sekmesi → **Sunum** preset'i → `akim_query` varyantı (`model.decoder: query`,
  `data.token_budget: 4096`, `data.n_query: 4096`; diğer ayarlar `akim_T4096` ile aynı). TRUBA'da
  `SWEEP=surrogate/configs/sweeps/prime_akim.yaml ONLY=akim_query bash cluster/truba/submit_sweep.sh`.
* Ayarlar: `data.n_query` (eğitimde öğe başına sorgu RWG'si; büyük = daha çok denetim, daha yavaş adım),
  `model.query_chunk` (çıkarımda parça boyu; yalnız bellek, sonuç değişmez), `model.query_farfield` (çıkarım uzak
  alanı sorgu akımlarından mı, token enterpolasyonundan mı), `loss.coef_tok` (token RWG'lerinde ek akım kaybı, varsayılan 0).
* Demo sekmesi, `export_guess` (Krylov başlangıç tahmini) ve `evaluate` sorgu modelini ek ayar olmadan kullanıyor.
  Akımlar tüm RWG'lerde doğrudan sorgu yolundan geliyor.

### 4f. Makaleye sadık AB-UPT (`model.arch: abupt`) (dal: `surrogate/abupt`)

**Neden.** §4e'deki `decoder: query` mevcut RcsOperator'ın üstüne eklenmiş bir sorgu decoder'ı: trunk hâlâ önbellekli
FPS token'ları, enterpolasyon yolu ve yerel mesajlaşma ile çalışıyor. `model.arch: abupt` ise AB-UPT'nin kendisini
(Alkin vd., TMLR 2025; resmî kod Emmi-AI/anchored-branched-universal-physics-transformers) RcsOperator'ın **yanında**
ayrı bir mimari olarak kuruyor (`rka_surrogate/abupt.py`, `AbuptOperator`; seçim `model.build_model`). Eski modlar
(`interp`, `xattn`, `query`) değişmedi.

**Makale öğesi → bizdeki karşılığı.** "Aynı" = makaledeki / resmî koddaki gibi; "Uyarlandı" = problemimiz gereği
değişti (gerekçesi yanında).

| Makale öğesi | Makalede | Bizde | Durum |
|---|---|---|---|
| Anchor seçimi | N noktadan düzgün (uniform) rastgele M anchor, her örnek ve her ileri geçişte yeniden çekilir; aynı zamanda veri artırımı (§3.2 denk. 9, §4.2) | N RWG'den düzgün rastgele A = `data.n_anchor` (16384) RWG, her `__getitem__`'de yeniden; FPS yok, enterpolasyon yok | Aynı |
| Anchor attention | Anchor'lar kendi aralarında tam öz-dikkat; sorgular aynı bloklardan aynı ağırlıklarla geçer, yalnız anchor'lara bakar (q sorgudan, k/v anchor'lardan) (§3.2) | Aynı; sorgular anchor'ları ve birbirini etkilemez | Aynı |
| Parçalı (chunked) çıkarım | Sorgular C'lik parçalarla, bellek O(M + C); anchor k/v'leri önbelleğe alınabilir (§3.2) | Tüm N RWG sorgu, `model.query_chunk` (8192) parçalarıyla; sonuç parça boyundan bağımsız. Demo sekmesi `encode` (geometri + anchor dalı) ve `decode_queries` (tüm RWG'ler) sonuçlarını (tasarım, parametre, frekans) başına saklıyor; uyarım parçaları ve yeni geliş açıları bunları yeniden kullanıyor | Aynı (+ demo önbelleği) |
| Geometri dalı | G geometri noktası → S süper düğüm (alt küme) → süper düğüm havuzlama: yarıçap grafiği (en çok 32 komşu), mesaj = sincos(dx, dy, dz, \|d\|) → MLP, komşular üzerinde ortalama, süper düğümün mutlak konumunun sincos'u ile birleştirme, Linear(2d → d); ardından 1 öz-dikkat bloğu (§3.1, Ek A.2, C.3) | Aynı yapı; geometri noktaları RWG orta noktaları (G = `data.geo_points` 65536, S = `data.geo_supernodes` 16384, K = 32) | Aynı |
| Havuzlama yarıçapı | Veri kümesine göre sabit (AhmedML / DrivAerML 0.25, ShapeNet-Car 9) (C.3) | `data.geo_radius: auto` = 2.5·√(toplam destek alanı / G), (x − merkez)/L birimlerinde; tasarım başına | Uyarlandı: konumlar uçak boyu L ile normalize; tasarımlar arası nokta yoğunluğu değişiyor, sabit yarıçap komşu sayısını değiştirirdi |
| Geometri mesajı | Yalnız göreli konum ve uzaklık (C.3) | + komşunun ortalama normali | Uyarlandı: PEC yüzey akımı yüzey yönelimine bağlı; makale ek girişlere (normaller gibi) izin veriyor (§3.1) |
| Dal yapısı | Yüzey + hacim dalı; ilk blok geometri tokenlarına çapraz dikkat ("p"), sonra dallar arası çapraz dikkat ("c") ile öz-dikkat dönüşümlü, son bloklar dala özgü (C.3) | Tek (yüzey) dalı: blok 0 = geometri tokenlarına çapraz dikkat (PerceiverBlock), ardından `n_blocks − 1` anchor-attention bloğu | Uyarlandı: hacim alanı yok (PEC yüzeyinde yalnız yüzey akımı); ikinci dal olmadığı için "c" blokları ve dala özgü son bloklar anlamsız |
| Boyut | ViT-tiny: 12 blok, 3 kafa, dim 192, MLP oranı 4, pre-norm, GELU (C.5.1) | Aynı (`akim_abupt` varyantı bunları açıkça ayarlıyor, çünkü temel yaml'lar dim 128 / 3 blok / 4 kafa) | Aynı |
| Konum kodlaması | Transformer sincos gömmesi + tüm bloklarda RoPE, ikisi de fp32; konumlar [0, 1000] aralığına (Ek A.6, C.3) | Aynı | Aynı |
| İlklendirme | trunc_normal(0.02), sıfır bias (resmî kod) | Aynı | Aynı |
| Girişler | Konum (§3.1: normaller gibi ek girişler mümkün) | sincos(konum) + RWG başına özellikler (normaller, kenar uzunluğu, dihedral, keskin kenar, eğrilik, destek) | Uyarlandı: §3.1'in izin verdiği ek girişler |
| Frekans koşullaması | Yok (CFD'de tek akış koşulu) | kL gömmesi → her pre-norm'da adaLN tarzı FiLM (ölçek/kayma, sıfırla ilklendirilmiş), geometri ve anchor/sorgu dalında | Uyarlandı: bir tasarım 9 frekansta; dalga boyu/boyut oranı fiziği belirliyor |
| Çıkış başlığı | Tek Linear → 4 yüzey değişkeni (C.3) | RcsOperator'ın uyarım başlığı (paylaşılan kod): her (nokta, uyarım) için uyarımla FiLM, teğet zarf, PO artığı (aydınlık tarafta 2 n×H_inc), faz çıkarımı exp(−j k k̂·x), RWG'ye izdüşüm → karmaşık katsayı I_n. Eğitilmemiş model = PO | Uyarlandı: çıktı tek alan değil, yüzlerce düzlem dalga uyarımının her biri için karmaşık akım |
| Uzak alan | — | Tüm N RWG katsayısından tam integral (`radiation_vector`); eğitimde varsayılan olarak hesaplanmıyor, `train.ff_every: k` ile her k adımda tüm N çözülüp σ/F/sektör kayıpları ekleniyor | Bizim ekimiz |
| Kayıp | Noktasal MSE, yalnız anchor'larda (Ek A.3 (i), ana metin); (iii) anchor + sorgu en iyisi | Uyarım başına göreli L2 (tasarım/frekans ölçeğinden bağımsız), anchor'larda; `data.n_query > 0` ile sorgularda ayrı ve eşit ağırlıklı terim ((iii), `akim_abupt_q`) | Uyarlandı: akım genliği frekans ve tasarımla onlarca dB değişiyor; MSE büyük örneklere baskın olurdu |
| Eniyileme | Lion, lr 5e-5, wd 0.05, %5 ısınma, kosinüs → 1e-6, gradyan kırpma 1, batch 1 (C.3, C.5.1) | Aynı (Lion depoda, ek bağımlılık yok; `min_lr_ratio` 0.02 × 5e-5 = 1e-6) | Aynı |
| EMA | 0.9999, değerlendirme EMA ağırlıklarıyla (C.5.3 ii) | Aynı (checkpoint EMA ağırlıklarını taşıyor) | Aynı |
| Eğitim süresi | 500 epoch (C.5.1) | `max_steps` 100000 (180 tasarım × 9 frekans = 1620 öğe/epoch → ≈ 62 epoch) | Uyarlandı: GPU bütçesi |
| Karışık hassasiyet | fp16 (Ek A.6) | A100'de bf16 | Uyarlandı: bf16 fp32 aralığında, GradScaler gerekmez; konum gömmesi/RoPE yine fp32 |
| Çıkarımda anchor'lar | Rastgele; değerlendirme 10 kez tekrarlanıp metrikler ortalanıyor (C.5.3 iv); Ek A.4'te sabit sorgu konumlarında anchor seçimine göre std | Tohumlu sabit çekim: (`data.eval_seed`, tasarım kimliği, frekans indeksi); çekim j = `eval_seed + j`. `--anchor-draws k`: k çekimin karmaşık katsayıları / uzak alanı ortalanıyor, σ ortalanmış uzak alandan; çekimler arası co-pol dB std'si `anchor_unc_db_mean` olarak raporlanıyor | Uyarlandı: tekrarlanabilirlik (aynı checkpoint her yerde aynı tahmin); makale metrikleri ortalarken biz tahmini ortalıyoruz — `export_guess`'in Krylov başlangıç tahmini de bundan yararlanıyor |
| Çok tohum (C.5.3 i) | 5 tohumun medyanı | Bu dalda otomatik değil (`sweep` tohumları elle) | Uygulanmadı |

**Çıkarım akışı** (`inference.py`): `load_model` → `build_model(cfg["model"])`; `inference_data_cfg` arch abupt için
`data.abupt = true`, `fine_features = true`, sorgu yok, FPS anchor ön-hesabı yok. Eval-mode veri kümesinin öğeleri
tohumlu anchor/geometri anahtarlarını (`a_idx`, `geo_idx`, `sn_idx`, `sn_nbr` + maskeler) taşıyor; elle kurulan
batch'ler (`export_guess`, demo) aynı kuralı `abupt_item_keys` ile uyguluyor (veri paketindeki `abupt_eval_rngs` +
`abupt_sample`). Model çıkarımda "full" kipinde: tüm N RWG sorgu, σ tam uzak alandan.

**Ölçülenler.** Henüz doğruluk ölçümü yok; GPU sonucu yok. Yalnız CPU birim testleri: tohumlu anahtarların kontrata
uyması (düzgün çekim, tekrar yok, yarıçap içinde, en yakın önce, süper düğüm kendi ilk komşusu), çekim ortalamasının
tanımı (F ve katsayıların ortalaması, σ = 4π|F̄|²), demo önbelleğinin önbelleksiz tek ileri geçişle aynı σ kesitini ve
akımı vermesi (`test_infer_abupt.py`, `test_demo_abupt.py`). Adım süresi, bellek, `val/coef_rel` ve σ RMS dB
ölçüldükçe §6'ya yazılacak.

**Kullanım.**
* Eğitim: "Model eğitimi" sekmesi → Sunum preset'i → `akim_abupt` (yalnız anchor kaybı, makalenin varsayılanı) veya
  `akim_abupt_q` (+ 16384 sorgu RWG'si, Ek A.3 (iii)).
* Değerlendirme: `python -m rka_surrogate.evaluate --runs <run> --shards "<veri>/*.h5" --anchor-draws 4`;
  akım hatası `python -m rka_surrogate.current_metrics --runs <run> --shards ... --anchor-draws 4`.
* Krylov başlangıç tahmini: `python -m rka_surrogate.export_guess --run <run> --shard ... --design d000042
  --freq-index 2 --anchor-draws 4 --out guess.h5`.
* GPU profili: `python -m rka_surrogate.tools.gpu_profile --arch abupt --N 66000 --E 32 --n-anchor 16384 --n-query 0`
  (`--n-query 16384` ile (iii)); hassasiyet karşılaştırması: `python -m rka_surrogate.tools.precision_check
  --synthetic 66000 --arch abupt --device cuda`.
* Demo sekmesi abupt modelini ek ayarsız açıyor. **"Doğrulama örneği aç"** düğmesi seçili modelin eğitim verisinin
  doğrulama tasarımlarını (eğitim shard'larında `data.val_fraction` hash kuralıyla val'e ayrılanlar + split'i "val"
  olarak saklananlar) sırayla açıyor: parametreleri ve frekansı o tasarımınkine ayarlıyor, tahmini çözücünün sakladığı
  çözümle yan yana gösteriyor (önceki / sonraki, "val örneği i / n").

## 5. Test protokolü (TRUBA veya Colab; GPU)

**Aşama 0, kurulum (bir kez).**
* TRUBA:
  * `sinfo -o "%P %G %c %m %l" | grep -i cuda` ile GPU kuyruklarını ve GPU başına çekirdek kuralını kontrol edin.
    Gerekirse `GPU_PARTITION`, `GPU_CPUS`, `GPU_MEM` ve `GPU_TIME` değerlerini (`cluster/truba/config.sh`) değiştirin.
  * `bash cluster/truba/setup_train_env.sh` imajı (`~/containers/rka_train.sif`) kurar ve birim testlerini koşar.
* Colab:
  * Notebook'taki kurulum hücresini çalıştırın (`pip install -e surrogate`).
  * Shard'lar Drive'da olmalı. `--out`'u Drive'a verin; bağlantı koparsa aynı komut kaldığı yerden sürer.

**Aşama 1, eleme (8 varyant × 1 tohum, 8000 adım).**
```bash
bash cluster/truba/submit_sweep.sh            # TRUBA: her varyant ayrı GPU işi (dizi)
# Colab (tek GPU, sırayla; bir oturuma sığmazsa --only ile bölün):
python -m rka_surrogate.sweep --sweep surrogate/configs/sweeps/arch_v1.yaml \
    --shards "/content/drive/MyDrive/rka/shards/*.h5" --out /content/drive/MyDrive/rka/sweeps/arch_v1 --only galerkin anchor
```
Bitince `SUMMARY=1 bash cluster/truba/submit_sweep.sh` (Colab'da: `... --summary-only`) ile `results.md` üretilir.
**Bana `results.md` dosyasını ve bir varyantın log'unun son 50 satırını gönderin.** Bir şey çökerse log'un tamamını
gönderin.

Ön kontrol (her şeyden önce, 5 dakika): aynı komuta `--only galerkin anchor_headmix --override train.max_steps=50`
ekleyip çalıştırın. Amaç bellek ve hız sorunlarını erken görmek. Log'daki `peak_gpu_gb` ve süre bana yeterli.

**Aşama 2, doğrulama.** Val RMS dB'si en iyi 2–3 varyant × 3 tohum, 30 000 adım:
```bash
ONLY="anchor anchor_headmix galerkin" SEEDS="0 1 2" OVERRIDES="train.max_steps=30000" bash cluster/truba/submit_sweep.sh
```
Karar ölçütü: tohumlar arası std'den büyük ve ≥ 0.3 dB fark. Seçim yalnız **val**'e göre yapılır; test ve ood yalnız
raporlanır. Kazanan sonraki turda (ölçekleme: dim, token bütçesi, ensemble) temel alınır.

**Tabloda bakılacaklar.**
* `val RMS dB`: Austin eşiği üstü eş-kutup σ hatası. Faz-4 hedefi: sektör ≤ 1 dB, desen ≤ 2 dB.
* `sector dB`: burun sektörü ortalama hatası.
* `Spearman`: tasarımlar arası sektör sıralaması. Hedef ≥ 0.9; asıl iş değeri bu, çünkü tasarım taraması sıralama
  ister.
* `ood`: eğitim kutusunun dışı, genelleme.
* `infer ms/exc` ve `GPU (GB)`: maliyet. Hedef ≥ 10³× hızlanma.

## 6. Sonuç tablosu (ölçüm geldikçe doldurulacak)

| Tur | Kazanan | val RMS dB | sektör dB | Spearman | not |
|---|---|---|---|---|---|
| arch_v1 aşama 1 | – | – | – | – | bekleniyor |

## 7. Sonraki adaylar (sonuca göre)

1. **Ölçekleme** (kazanan mimariyle): `dim` 128→192/256, `token_budget` 2048→4096, `n_anchors` 512→1024.
2. **Çok-doğruluklu ön eğitim:** PO etiketleri bedava; önce PO'ya, sonra MLFMA'ya eğitmek.
3. **Karşılıklılık (reciprocity) / ayna artırması:** monostatikte σ_pq simetrisi; `mirror_augment` zaten var,
   PRIME ailesinde açılıp açılmaması ölçülecek.
4. **Erwin tipi hiyerarşik yerel dikkat**, eğer `anchor_nomp` ile `anchor` arasındaki fark yerel yapının kritik
   olduğunu gösterirse.
5. **EFIE/CFIE kalıntı kaybı ve güveni** (U-PINet benzeri). Kullanıcı kararıyla şimdilik bekletiliyor.
6. **bf16-mixed eğitim** (A100/H100). Hız için; doğruluğu ayrıca ölçülmeli.

## 8. MLFMA çözücünün durumu

PLAN.md'deki 1M bilinmeyen kabul testi kabul eşiğini geçiyor:
* PEC küre, N = 1 004 670, CFIE.
* σ farkı −0.19 dB (tol 1e-3) / −0.026 dB (tol 1e-4).
* Matris-vektör hatası 2.5–6e-4 (hedef ≤ 1e-3).

Bu doğruluk surrogate etiketleri için yeterli. Etiket gürültüsü yaklaşık 0.2 dB ve bu, 1 dB'lik surrogate hedefinin
çok altında. Bu yüzden çözücü tarafında yeni doğruluk işi açılmadı; yalnız veri üretiminde ortaya çıkan performans
sorunları ele alınacak.
