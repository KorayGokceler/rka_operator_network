# Doğrulama ve sonuçların geçerlilik sınırları

| Doküman kodu | DOĞRULAMA |
|---|---|
| Revizyon | A |
| Tarih | 2026-12-30 |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | Ürün geliştirme ekibi |
| Onaylayan | |

| Revizyon | Tarih | Değişiklik |
|---|---|---|
| A | 2026-12-30 | İlk derleme |

Hesaplamalı elektromanyetik kodlarının doğrulanması için IEEE 1597.1'deki karşılaştırma türleri (analitik çözüm, başka
yöntem, başka kod, ölçüm) sıralama ölçütü olarak kullanılmıştır. Bu bir uygunluk beyanı değildir. Karşılaştırmaları
ürünü geliştiren ekip kendi araçlarıyla yapmıştır; **bağımsız bir doğrulama yapılmamıştır**.

"Kayıtlı" sütunu sayının alındığı dosyanın son değişikliğidir. Eski tarihli sayılar bugünkü sürümde yeniden
üretilmemiştir.

## 1. Analitik çözüme karşı

### 1.1 PEC küre, Mie serisi (bu sürümde koşuldu)

Yarıçap 1 m, bistatik, θi = 0, gözlem θ 0-180° (1° adım), φ = 0° ve 90°, yoğun MoM, CFIE. Tarih 2026-12-30, çözücü
`rka_solve 0.2.0`. Betikler: `validation/benchmarks.py` (ağ ve iş dosyası), `validation/compare.py` (karşılaştırma);
ham sonuç dosyaları depoda tutulmaz, betiklerle yeniden üretilir.

| Vaka | Ağ | N | RMS fark | En büyük fark | 0,5 dB RMS ölçütü |
|---|---|---|---|---|---|
| `sphere_ka1` | λ/10 | 120 | 0,86 dB | 1,80 dB | **sağlanmadı** |
| `sphere_ka1` (`--epw 30`) | λ/30 | 1 080 | 0,09 dB | 0,20 dB | sağlandı |
| `sphere_ka3` | λ/10 | 1 080 | 0,13 dB | 0,35 dB | sağlandı |
| `sphere_ka10` | λ/10 | 10 830 | 0,07 dB | 0,27 dB | sağlandı |
| `sphere_ka3_mono` (monostatik) | λ/10 | 1 080 | 0,08 dB | 0,13 dB | sağlandı |

Okunuşu: dalga boyuna göre küçük cisimlerde λ/10 yetmez; ağ, eğriliği de temsil etmelidir (ka = 1'de 120 bilinmeyen
küreyi kaba bir çokyüzlü yapar).

Kullanım kılavuzundaki örnek (300 MHz, N = 4 320, [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md), bölüm 4): RMS 0,17 dB
(θθ), 0,07 dB (φφ); en büyük nokta farkı 1,5 dB (θθ).

Aynı kürenin otomatik testleri: `tests/integration/test_rka_solve.py`.

### 1.2 PEC küre, üretim ayarlarıyla MLFMA (kayıtlı, 2026-12-16)

Yarıçap 10 cm, MLFMA 3 basamak, GMRES toleransı 1e-3. Kaynak: `docs/validation/drive_shards.md` bölüm 5; betik
`docs/validation/scripts/check5_sphere.py`; ham sonuç `docs/validation/results/kure_mie_8ghz.json`,
`docs/validation/results/kure_mie_15ghz.json`.

| Frekans | N | Ortalama fark | En büyük fark |
|---|---|---|---|
| 8 GHz (ka = 16,8) | 30 720 | 0,04-0,05 dB | 0,25 dB |
| 15 GHz (ka = 31,4) | 122 880 | 0,03-0,04 dB | 0,21 dB |

### 1.3 PEC levha, fiziksel optik (bu sürümde koşuldu)

0,5 m × 0,5 m levha, 3 GHz, EFIE, N = 8 982, monostatik θ 0-60°. Tarih 2026-12-30, `rka_solve 0.2.0`; vaka `plate_po`
(`validation/benchmarks.py`), çözücü tipi **doğrudan** olarak değiştirilerek.

| Açı | Fark |
|---|---|
| Dik geliş (θ = 0) | -0,10 dB |
| θ ≤ 10°, en büyük | φφ 1,1 dB; θθ 3,3 dB |
| θ 0-60°, RMS (en büyük) | 3,7 dB (9,5 dB) |

Fiziksel optik kenar kırınımını içermez; dik geliş dışındaki farklar çözücü hatasının ölçüsü **değildir** ve bu vaka
yalnız dik geliş denetimi olarak kullanılabilir. Vakanın hazır iş dosyasındaki yinelemeli çözücü ayarı bu levhada
o sürümde yakınsamıyordu (BS-13); sonraki ölçüm bölüm 2.1'dedir.

## 2. Başka yönteme karşı

| Karşılaştırma | Ölçüt | Kanıt |
|---|---|---|
| MLFMA ile yoğun MoM ve Mie | otomatik test | `tests/integration/test_rka_solve.py` (`test_mlfma_vs_dense_and_mie`), `core/mlfma/tests/test_mlfma.cpp` |
| Yinelemeli ile doğrudan çözüm | σ farkı 0,01 dB'den küçük | `tests/integration/test_rka_solve.py` (`test_iterative_matches_direct`) |
| Üretim ayarı ile 100 kat sıkı ayar (PRIME, 10 GHz, N = 66 474) | σ farkı en çok 0,022 dB; akım katsayıları %5-10 | `docs/validation/drive_shards.md` bölüm 4, `docs/validation/results/check4_resolve.json` (2026-12-16) |

### 2.1 Açık yüzeyde yinelemeli çözüm (2027-01-01)

0,5 m × 0,5 m levha, EFIE, tolerans 1e-3, ön koşullayıcı **Otomatik**; 2 iş parçacığı, paylaşılan Intel Xeon 2,1 GHz. Ölçen:
çözücünün kendisi; ham sonuç `docs/validation/results/acik_yuzey_levha.json`.

İterasyon sayısı (θ = 40°, θ polarizasyonu):

| Frekans, ağ | N | Yöntem | Önce | Sonra |
|---|---|---|---|---|
| 1,5 GHz, λ/10 | 2 312 | MLFMA | 20 | 20 |
| 1,5 GHz, λ/20 | 8 982 | MLFMA | 173 | 31 |
| 3 GHz, λ/10 | 8 982 | MLFMA | 26 | 26 |
| 3 GHz, λ/10 | 8 982 | MoM, GMRES | yakınsamadı (1000 iterasyon, 5,3e-3) | 26 |
| 3 GHz, λ/20 | 45 772 | MLFMA | yakınsamadı (500 iterasyon, 1,05e-3) | 39 |
| 6 GHz, λ/10 | 45 772 | MLFMA | 33 | 33 |
| 6 GHz, λ/20 | 164 549 | MLFMA | yakınsamadı (400 iterasyon, 1,5e-3) | 47 |

Doğrudan (LU) çözüme göre eş polarizasyon RCS farkı, monostatik θ = 0-85°, 5° adım, iki polarizasyon (36 uyarımın hepsi
yakınsadı):

| Frekans, ağ | N | MLFMA, en büyük (RMS) | MoM ve GMRES, en büyük (RMS) |
|---|---|---|---|
| 1,5 GHz, λ/10 | 2 312 | 0,039 dB (0,011) | 0,031 dB (0,009) |
| 1,5 GHz, λ/20 | 8 982 | 0,021 dB (0,007) | 0,012 dB (0,005) |
| 3 GHz, λ/10 | 8 982 | 0,047 dB (0,013) | 0,039 dB (0,011) |
| 3 GHz, λ/14 (N > 15 000: otomatik seçim MLFMA) | 16 936 | 0,026 dB (0,012) | ölçülmedi |

Başka açık biçimler (boru, iki yüzlü köşe, kupa, yarıklı levha, bir kenarı λ/60 olan levha) ve denenen ön koşullayıcılar:
`core/mlfma/README.md`, "Open surfaces". **Sınır:** birbirine λ/50 uzaklıktaki iki açık levhada çözüm yakınsar ama MLFMA sonucu
LU'dan 1,3 dB'ye kadar ayrılır (850 bilinmeyen; N 15 000'e kadar otomatik seçim LU'dur); λ/200 aralıkta 300 iterasyonda
yakınsama görülmedi. Uygulama iki durumu da sonuçta uyarı olarak gösterir.

## 3. Başka koda ve ölçüme karşı: Austin PRIME (kayıtlı, 2026-12-15 ve 16)

UT Austin RCS Benchmark Suite'in yayımladığı referans hesap ve ölçüm; θ = 90°, φ 0-180°. Ölçüt: iki eğri
max(ref) - 80 dB'de kırpılır, φ boyunca ortalama |fark|. Kaynak: `docs/validation/drive_shards.md` (Ek, Ek 2); betikler
`docs/validation/scripts/austin_study.py`, `docs/validation/scripts/austin_analyze.py`; ham sonuç
`docs/validation/results/austin_study.json`.

| Frekans, ağ | VV-referans | VV-ölçüm | HH-referans | HH-ölçüm |
|---|---|---|---|---|
| 2,58 GHz, N = 10 608 | 0,51 dB | 0,86 dB | 0,63 dB | 0,77 dB |
| 2,58 GHz, N = 27 585 (en ince) | 0,19 dB | 0,53 dB | 0,22 dB | 0,42 dB |
| 5,12 GHz, N = 38 439 (en ince) | 0,16 dB | 0,95 dB | 0,41 dB | 0,86 dB |

Yayımlanan 7 ve 10,25 GHz verisiyle karşılaştırma raporda yoktur.

## 4. Büyük problem

1 004 670 bilinmeyenli PEC küre, 4 çekirdek: toplam 141 s, en yüksek bellek 7,2 GB, Mie'ye göre monostatik -0,19 dB
(tolerans 1e-3). **Tek bir koşu, tek bir cisim**; kaynak `core/mlfma/README.md` (2026-12-01), betik
`core/mlfma/bench/bench_scaling.cpp`. Bu sürümde yinelenmedi; süre ve bellek için güvence değildir.

## 5. Vekil model

- Uzak alan hesabının çözücününkiyle aynı olduğu otomatik testle sınanır (`surrogate/tests/test_farfield.py`).
- Planlama notunda kayıtlı model hatası: ortalama göreli hata %14,9, φ polarizasyonunda %20,0
  (`docs/arsiv/OPTIMIZATION_PLAN.md`, 2026-12-24). Notta veri seti, büyüklük tanımı ve model sürümü yazılı değildir; **kabul
  kanıtı sayılamaz**.
- Teslim edilecek her model için doğruluk, o modelin test tasarımlarında ölçülüp (**Model eğitimi** sayfasındaki
  doğruluk tablosu) teslim kaydına eklenmelidir.

## 6. Geçerlilik sınırları

| Konu | Sınır |
|---|---|
| Malzeme | yalnız PEC; dielektrik, kaplama, soğurucu yok |
| Ortam | serbest uzay; yer, deniz, çoklu cisim yok |
| Sınanan boyut | otomatik testlerde birkaç bin bilinmeyene kadar; kayıtlı koşularda 122 880'e kadar karşılaştırmalı, 1 004 670 tek koşu |
| Ağ | kenar en çok λ/10; küçük ve eğri cisimlerde daha ince (bölüm 1.1); keskin kenarlarda yakınsama denetlenmeli |
| Açık yüzey | EFIE; birbirine çok yakın açık yüzeylerde yinelemeli çözüm yakınsamayabilir ya da MLFMA hatası büyüyebilir (bölüm 2.1) |
| Vekil model verisi | ürünle üretilen veri setlerinde θ = 90° (yatay kesit) ağırlıklıdır; başka yükseliş açıları için veri gerekir |
| Akım doğruluğu | yüzey akımı RCS'den daha az kesindir (üretim ayarında %5-10) |

## 7. Eksikler

- EMCC ölçüm verisi depoda yoktur (`validation/reference/` boştur); ogive, badem, çift ogive ve koni-küre
  karşılaştırmaları yapılmamıştır. Badem, çift ogive ve koni-küre geometrileri yayımlanan tanımlardan **yeniden
  kurgulanmıştır** (`validation/README.md`).
- Müşterinin problem sınıfındaki (boyut, frekans, malzeme) cisimlerle karşılaştırma yoktur.
- 1 milyon bilinmeyenli koşu yinelenmedi.
- Vekil model için sürüm bazlı, veri seti belli bir doğruluk raporu yoktur.
- Bağımsız (ekip dışı) doğrulama yoktur.
