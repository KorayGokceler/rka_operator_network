# Doğrusal uyarım başlığı: küçük veride karşılaştırma

Ölçüm tarihi: 1 Ocak 2027. İş paketi A1. Kod: `surrogate/rka_surrogate/linear_head.py`, ayar:
`surrogate/configs/sweeps/linear_head.yaml`.

## Soru

Sabit geometri ve frekansta akım, gelen alanın doğrusal fonksiyonudur: I = Z⁻¹·V. Bugünkü başlık (`film`) bunu
örneklerden öğrenir. Doğrusal başlık (`linear`) yapısı gereği sağlar: matrisleri geometri üretir, gelen dalga onlardan
aktivasyon olmadan geçer. Aynı parametre ve adım sayısıyla hangisi daha doğru?

## Kurulum

- Veri: küçük parametrik uçak ailesi, 2922 bilinmeyen, 2,5 GHz, cisim boyu 1,3 λ. 96 eğitim, 16 doğrulama, 16 test, 16
  aile dışı (`ood`) tasarım; tasarım başına 91 açı × 2 polarizasyon, bütün akımlar çözücüden.
- Eğitimde tasarım başına 5, 10 ya da 20 rastgele açı; değerlendirme bütün açılarda.
- Gövde `galerkin`, genişlik 96, 3 blok, 256 token; 2016 adım, yığın 2, 3 tohum, işlemcide tek iş parçacığı.
- Değişkenler: `film` (0,86 M parametre), `film_headmix` (başlıkta tokenlar arası dikkat, 0,89 M), `linear_po` (PO + doğrusal
  harita, 0,88 M), `linear` (tam doğrusal, 0,88 M).
- Ölçü: bütün bilinmeyenlerde akımın göreli L2 hatası; σ için dB karekök ortalama. ± tohumlar arası standart sapmadır.

## Sonuç

Model seçimi yalnız doğrulama bölümüyle yapıldı:

| Başlık | Akım hatası, 5 açı (%) | 10 açı (%) | 20 açı (%) | σ hatası, 20 açı (dB) | Çıkarım (ms/uyarım) |
|---|---|---|---|---|---|
| `linear` | 25,5 ± 0,0 | 25,1 ± 0,1 | 25,2 ± 0,1 | 1,26 ± 0,01 | 3,2 |
| `linear_po` | 27,9 ± 0,2 | 27,5 ± 0,1 | 27,7 ± 0,1 | 1,33 ± 0,03 | 3,1 |
| `film` | 32,4 ± 0,8 | 31,2 ± 0,6 | 31,7 ± 0,3 | 1,37 ± 0,05 | 1,7 |
| `film_headmix` | 34,7 ± 0,3 | 33,8 ± 0,7 | 34,6 ± 0,5 | 1,41 ± 0,06 | 2,6 |

Test ve aile dışı tasarımlar seçimden sonra bir kez ölçüldü. Her hücre: akım hatası (%) / σ hatası (dB).

| Başlık | Test, 5 açı | Test, 10 açı | Test, 20 açı | Aile dışı, 20 açı |
|---|---|---|---|---|
| `linear` | 25,6 / 1,38 | 25,2 / 1,25 | 25,3 ± 0,1 / 1,24 ± 0,03 | 26,3 ± 0,1 / 1,40 ± 0,03 |
| `linear_po` | 27,9 / 1,41 | 27,5 / 1,39 | 27,7 ± 0,0 / 1,26 ± 0,01 | 28,7 ± 0,1 / 1,41 ± 0,03 |
| `film` | 32,4 / 1,55 | 31,3 / 1,40 | 31,7 ± 0,3 / 1,44 ± 0,09 | 32,9 ± 0,3 / 1,76 ± 0,01 |
| `film_headmix` | 34,8 / 1,60 | 33,8 / 1,60 | 34,7 ± 0,5 / 1,55 ± 0,03 | 35,7 ± 0,5 / 1,86 ± 0,05 |

Sıra doğrulamadakiyle aynı. `linear` ile `linear_po` arasındaki σ farkı 20 açıda tohum farkı düzeyindedir; akım farkı değildir.

## Enterpolasyon tabanı

Akım tokenlardan bütün bilinmeyenlere en yakın 4 tokenla yayılınca, token akımları kusursuz olsa bile hata kalır. Doğrulama
tasarımlarında en küçük kareler ile bulunan taban (256 token = 75 token/λ²):

| Token | Taban, ortalama akım hatası (%) |
|---|---|
| 256 (bu karşılaştırma) | 19,0 |
| 512 | 13,5 |
| 1024 (4 tasarım) | 5,9 |

Yani `linear` başlığın %25'lik hatasının büyük kısmı modelden değil yayma adımından gelir. Başlığın her bilinmeyende
doğrudan okunması (`model.decoder: query`) bu tabanı kaldırır; 1 milyonluk İHA ayarı (`uav_1m_linear.yaml`) böyledir.

## Karar

`linear`, `po_residual: false`. Her açı sayısında en düşük akım hatası onda ve fark tohumlar arası farkın çok
üstünde. σ hatası da 10 ve 20 açıda en düşük, 5 açıda `linear_po` ile eşit.

## Sınırlar

- Küçük cisim (1,3 λ), tek frekans, 96 tasarım ve kısa eğitim. 1 milyon bilinmeyende aynı kazanç ölçülmedi.
- Hata 5 açıdan 20 açıya neredeyse değişmiyor: burada sınırlayan açı sayısı değil. Çok dalga boylu cisimde farklı olabilir.
- Doğrusal başlık adım başına yaklaşık 1,5 kat, çıkarımda 1,8 kat yavaş.
- Uzak etkileşim blok başına 64 düzlem dalgayla temsil edildi; büyük cisim için az kalır.
- Doğrudan okuma (`query`) bu tabloda yok; yalnız birim testleri ve küçük bir uçtan uca koşusu var.
