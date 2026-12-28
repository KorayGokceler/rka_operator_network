# Güven skoru: yerel ölçekli, tasarım bazında gruplanmış conformal kalibrasyon

Kod: `surrogate/rka_surrogate/confidence.py`, `backend/app/demo.py` (`confidence`, `calibrate_steps`), Demo sayfasında
"Güven" bölümü. Testler: `surrogate/tests/test_confidence.py`, `backend/tests/test_demo_confidence.py`,
`frontend/src/pages/DemoPage.test.tsx`.

**Durum:** kapsama sentetik hatalarla (tekrarlanan simülasyon) sınandı; eğitilmiş bir modelle ve gerçek çözücü
etiketleriyle henüz ölçülmedi. Ölçmek için: aşağıdaki `--eval-splits test ood` komutu.

## Skor ne demek?

"RCS kesitinin RMS hatası, %84 olasılıkla 3 dB'nin altında." Tolerans arayüzden seçilir (1 / 2 / 3 / 5 dB).
≥ %80 yüksek, ≥ %50 orta, altı düşük. Yanında verilenler (%90 düzeyinde): açı başına hata bandı, kesitin RMS hatası
için üst sınır, seçili φ'deki yüzey akımının göreli L2 hatası için üst sınır.

## Nasıl hesaplanır?

1. **Belirsizlik ölçeği u(x).** log|hata| üzerinde küçük bir ridge regresyonu. Girdiler tahmin anında bilinir:
   tahminin yayılımı, eğrinin biçimi (tepeye göre düzey, eğim, null), frekans, polarizasyon, açı, eğitim tasarımlarına
   parametre uzaklığı. Yayılım ve uzaklık katsayıları ≥ 0: daha çok anlaşmazlık güveni hiçbir zaman artırmaz.
   Yayılım kaynağı: topluluk üyeleri (`train.ensemble`, m0, m1, ...) varsa onlar; tek AB-UPT modelinde 4 anchor
   çekilişi; diğer tek modellerde yayılım yoktur, yalnız öteki girdiler kullanılır.
2. **Kalibrasyon.** Eğitimde kullanılmayan doğrulama tasarımlarında s = |hata| / u hesaplanır. Bağımsız örnek açı değil
   *tasarımdır*; k tasarımının N_k skorunun her biri 1 / ((K+1) N_k) ağırlık alır, 1 / (K+1) kütle sonsuzda kalır (HCP).
3. **Sonuç.** Bant = q·u; skor = P(s ≤ tolerans / u). Skor K/(K+1)'i aşamaz: 5 tasarımla en çok %83.
4. **Kapsam denetimi.** Şekil, eğitim verisine kalibrasyondaki tüm tasarımlardan uzaksa ya da frekans kalibre
   edilmemişse sonuç "kapsam dışı" işaretlenir.

## Neden bu yöntem?

| Seçenek | Karar |
|---|---|
| Ham topluluk / MC-dropout std | Tek başına olasılık değildir, kalibre edilmemiştir. Yayılım yalnız u'nun girdisi. Topluluk, Transolver karşılaştırmasında MC-dropout ve Laplace'tan iyi (2606.17513). |
| Sabit genişlikli conformal | Kapsar ama her tahmine aynı bandı verir; iyi ve kötü tahmini ayırmaz. |
| Açıları bağımsız sayan conformal | Aynı tasarımın açıları bağımlıdır: yeni tasarımda eksik kapsar (testte gösterildi). |
| **Yerel ölçekli + gruplu conformal** | Seçildi. Modeli yeniden eğitmek gerekmez, her mimaride çalışır. |
| Fiziksel rezidü ‖ZI−V‖/‖V‖ | Güçlü bir işaret (2607.10333), ama tahmin başına MLFMA kurulumu + çarpımı ister; etkileşimli ekrana uygun değil. İkinci aşama için aday (NEURAL_OPERATOR_PLAN §7.1). |

## Sınırlar

- Garanti ortalamadır (tasarımlar üzerinden) ve yeni tasarım kalibrasyondakilere benziyorsa geçerlidir. Tek bir açı ya da
  tek bir tasarım için garanti değildir; bant açıların ortalama %90'ını kapsar, eğrinin tamamını değil.
- u, tasarım katlarıyla çapraz uydurulur; bu yüzden HCP'nin sonlu örnek teoremi birebir değil, yaklaşık geçerlidir.
- Val tasarımları checkpoint seçiminde de kullanılır: skor biraz iyimser olabilir. Ayrı tasarım varsa
  `--calib-splits` ile onları verin.
- %90 düzeyi için en az 9, kalibrasyon için en az 5 doğrulama tasarımı gerekir. −80 dBsm altındaki etiketler sayılmaz.

## Kullanım

Demo → Güven → "Güveni kalibre et" (arka planda; `<run>/confidence.json`). Ya da komut satırından:

    python -m rka_surrogate.confidence --run <run> --device cuda --eval-splits test ood

`--eval-splits` görülmemiş tasarımlarda gerçek kapsamayı yazar. Model ağırlığı değişirse kalibrasyon geçersiz sayılır.

## Kaynaklar

[Lee, Barber, Willett: HCP](https://arxiv.org/abs/2306.06342) ·
[Dunn, Wasserman, Ramdas](https://arxiv.org/abs/1809.07441) ·
[Gopakumar vd.: surrogate'lar için conformal](https://arxiv.org/abs/2408.09881) ·
[Wang vd.: FNO, yerel ölçek](https://arxiv.org/abs/2606.08654) ·
[Millard vd.](https://arxiv.org/abs/2509.04623) ·
[NeuroForge: rezidü](https://arxiv.org/abs/2607.10333) ·
[Vendrell-Gallart vd.: UQ karşılaştırması](https://arxiv.org/abs/2606.17513)
