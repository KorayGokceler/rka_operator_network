# RWG · Codex ile model eğitimi

## Arayüzde ilk çalışma

1. [Sunum defterini](../notebooks/rka_sunum.ipynb) Colab'da açın. Dal alanında `codex/anchored-rwg` seçili olmalı. Eğitim için GPU oturumu tercih edin. Mevcut HDF5 dosyalarını `MyDrive/rka/shards` altına koyun.
2. Hücreyi çalıştırın. Açılan arayüzde **Model eğitimi → Yeni eğitim** altında dosyaları işaretleyin. Geçerli akım katsayıları içeren, eğitim ve doğrulama tasarımları ayrılmış shard'lar kullanın.
3. **RWG · Codex → Anchored** seçin. Eğitime benzersiz bir ad verin. İlk denemede batch değerini 1 tutun. **Otomatik ayarla** tam alan hesabını ölçer. Ölçülen süre karma eğitimin adım süresinden uzun olabilir.
4. **Sonda değerlendir** açıkken **Eğitimi başlat** düğmesine basın. **Eğitimler** sekmesinde ilerlemeyi takip edin. Colab çalışma zamanı açık kalmalı. Kayıtlar ve metrikler varsayılan olarak `MyDrive/rka/models/<eğitim adı>` altına yazılır.
5. Kısa bir bağlantı testi için 5 adım yeterli. İlk doğrulamadan önce biten koşuda en iyi kayıt alanı boş kalabilir. Son kayıt değerlendirilebilir. Karşılaştırma için en az bir doğrulama turunu tamamlayın.

| Başlangıç ayarı | GPU | CPU |
|---|---:|---:|
| Token üst sınırı / anchor sayısı | 4096 / 1024 | 256 / 64 |
| Komşu token sayısı | 8 | 8 |
| Öğe başına uyarım / akım etiketli üst sınır | 16 / 8 | 8 / 4 |
| Akım adımı başına RWG sorgusu | 8192 | 512 |
| Tam alan aralığı | 4 | 4 |
| İlk akım adımları | 0 | 0 |
| Keskin kenar payı | 0,20 | 0,20 |
| Adım sayısı / doğrulama aralığı | 40000 / 1000 | 300 / 100 |

Bunlar donanım ayarı öncesindeki değerlerdir. Otomatik ayarları ve karşılaştırma koşularının son değerlerini `config.json` üzerinden kontrol edin.

## Model ve eğitim

**Interp** token akımlarını sabit enterpolasyonla RWG'lere taşır. **XAttn** her RWG için yerel komşulardan bir düzeltme öğrenir. **Anchored** iki ek işlem kullanır. Önce her RWG'nin özellikleri ve en yakın token'a göre konumu küçük bir ağdan geçer. Mesajlar destek alanlarıyla ağırlıklandırılarak token'larda toplanır. Ardından her yerel sorgu, omurgada seçilen global anchor'ları üç boyutlu RoPE ve alan ağırlıklarıyla okur. Sorgular anchor'ları değiştirmez. Bu tasarım AB-UPT'den esinlenir ve RKA'nın faz, fiziksel optik ve uzak alan hesaplarını korur.

- **Tam alan aralığı** 4 ise 1, 5, 9… numaralı adımlar tüm mesh üzerinden akım, uzak alan, σ ve sektör kayıplarını hesaplar. Aradaki adımlar yalnızca etiketli akımı kullanır. Aralık 1 ve ilk akım adımları 0 iken her adım tam alan hesabı yapar.
- **İlk akım adımları** tam alan döngüsünden önce yapılan akım adımlarının sayısıdır. Batch içinde geçerli akım etiketi olmayan bir örnek varsa o adım tam alan hesabına döner. Dışa aktarılmamış frekanslar ve sonlu olmayan akım vektörleri maskelenir.
- **RWG sorgu sayısı** akım adımlarındaki çözüm noktalarını sınırlar. 0 veya mesh büyüklüğüne eşit ya da daha yüksek değer tüm noktaları kullanır. Akım adımlarında uzak alan integrali kurulmaz. Keskin kenar payı 0,20 iken çekiliş olasılığının %80'i tüm geçerli noktalara, %20'si keskin kenarlara eşit dağıtılır. Aynı nokta birden fazla seçilebilir. Hata toplamı ters olasılık ağırlığıyla tahmin edilir. Payda etiketli akımın tam enerjisidir.
- **Bellek sınırı** geometri ve etiketler tüm mesh için taşınır. Akım adımlarında geometri yine tüm RWG'lerden toplanır. Tam alan, doğrulama ve son değerlendirme tüm RWG'leri çözer. Sorgu sayısını azaltmak bu adımların tepe belleğini düşürmez. Bellek yetmezse batch 1 ile başlayın, `model.grad_checkpoint` açın ve `model.exc_chunk` ile `model.dec_chunk` değerlerini küçültün.

## Karşılaştırma

Aynı dosyaları, ayrılmış frekansları, seed'i, token bütçesini, batch ve uyarım sayılarını koruyun. Üç ayrı adla **Anchored**, **XAttn** ve **Interp** çalıştırın. Model etkisini ayırmak için önce hepsinde aynı takvimi kullanın. Örneklemenin etkisini ölçmek için aynı modeli ayrıca tam alan aralığı 1 ile eğitin. Eşit adım sayısı ve eşit duvar süresi sonuçlarını ayrı raporlayın.

En iyi kaydı doğrulamadaki tam akım bağıl L2 hatası (`val/coef_rel`) seçer. Doğrulamada geçerli akım yoksa `val/loss` kullanılır. Testte akım bağıl L2 ortalaması ve p90, σ RMS (dB), süre ve tepe GPU belleğini karşılaştırın. Eğitimde `query_step` log aralığındaki akım adımlarının payıdır. `query_rel` örneklenmiş tahmindir. Kayıp terimleri yalnızca hesaplandıkları adımlarda ortalanır.

Aynı üç modeli komut satırından çalıştırmak için depo kökünde aşağıdaki komutu kullanın. [Deney ayarları](../surrogate/configs/sweeps/anchored_rwg.yaml) varsayılan olarak 0, 1 ve 2 seed'lerini kullanır. İlk denemeyi kısaltmak için komuta `--seeds 0` eklenebilir.

```bash
PYTHONPATH=surrogate:python python -m rka_surrogate.sweep \
  --sweep surrogate/configs/sweeps/anchored_rwg.yaml \
  --shards 'data/*.h5' --out sweeps/anchored_rwg
```

T4096 ve T8192 etkisini ayrıca ölçmek için arayüzde **Token (T)** değerini 8192 yapıp aynı koşuyu yeni bir adla başlatın. Komut satırında ayrı bir çıktı klasörü seçip `--override data.token_budget=8192` ekleyin. Anchor sayısı 1024 olarak kalsın. Voxel örnekleme bütçenin altında kalabildiği için gerçek token sayısını da kaydedin.

## Sentetik ölçümü tekrarlama

Aşağıdaki komutlar rastgele etiketli küreler üzerinde tek tek ileri hesap, geri yayılım ve AdamW güncellemesi yapar. Komutları depo kökünden çalıştırın. `--variant XAttn` veya `--variant Interp` ile modeli, `--device cuda` ile cihazı değiştirebilirsiniz. Araç FP32 kullanır ve CUDA'da PyTorch'un ayırdığı tepe belleği bayt olarak verir. Süreye mesh hazırlama, doğrulama, EMA ve dosya erişimi dahil değildir. İlk adımda optimizasyon durumunun oluşturulması da süreye girer.

```bash
export PYTHONPATH=surrogate:python
python -m rka_surrogate.tools.rwg_smoke --n 66500 --steps query full
python -m rka_surrogate.tools.rwg_smoke --n 1000000 --steps query query
python -m rka_surrogate.tools.rwg_smoke --n 1000000 --exc 2 --steps full
```

`--n` yaklaşık RWG sayısıdır. Araç gerçek sayıyı ilk satırda gösterir. Büyük tam alan denemesinde bellek tüketimini sınırlamak için uyarım sayısı ikiye indirilmiştir. Bu testler yalnızca hesaplamanın tamamlandığını ve değerlerin sonlu kaldığını kontrol eder. Fiziksel doğruluk için çözücü etiketli bağımsız test tasarımları gerekir.
