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
