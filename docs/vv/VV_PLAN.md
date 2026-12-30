# Doğrulama ve geçerleme (V&V) planı — Crest Studio

Bu plan MIL-STD-3022 başlıklarını izler; standarda uygunluk ya da sertifika beyanı değildir. Rapor elle yazılmaz:
`python -m validation.run` üretir (`report.json`, `report.md`).

```bash
python -m validation.run --suite quick --solver <rka_solve yolu> --out <klasör>
```

Çıkış kodu: 0 tüm ölçütler sağlandı, 1 bir ölçüt sağlanmadı ya da bir durum çalışmadı, 2 çözücü bulunamadı.
Çalışmayan durum raporda "ÇALIŞMADI" görünür, geçmiş sayılmaz.

## 1. Kullanım amacı

| Parça | Ne için | Ne için değil |
|---|---|---|
| Çözücü (MoM / MLFMA) | PEC cisimlerin serbest uzayda uzak alan RCS'i | Kaplama, soğurucu, dielektrik; yer ya da deniz yüzeyi; yakın alan |
| Vekil model | Parametrik bir tasarım ailesi içinde hızlı tahmin ve tasarım sıralama | Çözücü doğrulaması olmadan karar ya da teslim edilecek değer |
| Optimizasyon | Aday tasarım bulmak; adaylar çözücüyle doğrulanır | Doğrulanmamış bir adayı "en iyi" saymak |

## 2. Varsayımlar

- Yüzey mükemmel iletkendir (PEC), ortam serbest uzaydır; zaman uyumu `exp(+jωt)`.
- Geometri üçgen ağla temsil edilir. Ölçüt: en uzun kenar λ/8'den uzunsa sonuçta "kaba ağ" uyarısı verilir
  (`backend/app/results_checks.py`).
- Yakınsamayan uyarımlar sonuçta işaretlenir.

## 3. Kabul ölçütleri (hızlı takım)

| Durum (`report.json`) | Referans | Ölçüt |
|---|---|---|
| `sphere_ka1_bistatic` | Mie serisi, λ/20 | RMS ≤ 0,3 dB; en büyük ≤ 0,75 dB; FSV GDM ≤ 0,1 |
| `sphere_ka3_refinement` | Mie serisi, λ/10 ve λ/20 | RMS ≤ 0,2 ve ≤ 0,06 dB; ağ inceltince hata en az 2,5 kat küçülür |
| `sphere_ka3_monostatic` | Mie serisi | en büyük ≤ 0,5 dB |
| `dense_vs_mlfma` | yoğun MoM | MLFMA farkı ≤ 0,05 dB |
| `plate_broadside_and_po` | 4πA²/λ²; fiziksel optik (0–6°) | dik gelişte ≤ 0,3 dB; RMS ≤ 0,3 ve en büyük ≤ 0,5 dB |
| `reciprocity` | kaynak–gözlem değişimi | tepe −30 dB üstünde fark ≤ 0,1 dB |
| `optical_theorem` | optik teorem | saçılan güç ile ileri genlik farkı ≤ %3 (Mie'ye göre fark yalnız bilgi olarak verilir) |

Sınırlar `validation/run.py` içindedir. Bir sınır yalnız gerekçesi yazılarak değiştirilir; testi geçirmek için
gevşetilmez. Fiziksel optik yalnız dik gelişe yakın açılarda referanstır; daha geniş açıda ölçüt kullanılmaz.

Büyük modeller (milyon bilinmeyen, uçak karşılaştırma geometrisi) hızlı takımda yoktur; daha önceki çalışmalar
[`docs/validation/`](../validation/) klasöründedir ve elle adım gerektirir.

## 4. Vekil modelin değerlendirilmesi

- Her model için model kartı: `python -m rka_surrogate.card --run <eğitim klasörü> --eval eval.json`.
- Hata yalnız eğitimde ve model seçiminde kullanılmayan test (ve dağılım dışı) tasarımlarında bildirilir.
- Aynı tasarım iki bölümde ise eğitim başlamaz.
- Model kartı yoksa arayüz "Doğruluğu ölçülmedi" yazar; eğitim aralığı dışındaki istek reddedilir.
- Kabul sınırı müşteri ile belirlenir; bu planda model için sayısal bir kabul sınırı **yoktur**.

## 5. Sınırlar ve bilinen eksikler

- Ölçüm verisiyle (anekoik oda, açık saha) karşılaştırma yapılmamıştır.
- Badem, çift ogiv ve koni-küre geometrileri yayımlanmış ölçülerin yeniden kurulmuş halidir; referans verisi
  depoda yoktur, bu durumlar için geçti/kaldı kararı verilmez.
- FSV, Duffy vd. (2006) formülleriyle hesaplanır; IEEE 1597.1 metniyle karşılaştırılmamıştır.
- Eğitim etiketlerinin ağ yakınsaması hatası tüm frekanslarda ölçülmemiştir (bkz.
  [`docs/validation/drive_shards.md`](../validation/drive_shards.md)).

## 6. Roller

| Rol | Kim | Not |
|---|---|---|
| Geliştirme ve test | proje ekibi | Geliştiren ve test eden aynı ekiptir |
| Bağımsız geçerleme | atanmadı | Müşteri ya da üçüncü taraf |
| Kabul | müşteri | Kullanım amacı ve sınırları onaylar |

## 7. Riskler

| Risk | Etkisi | Önlem |
|---|---|---|
| Vekil model aralık dışında kullanılır | yanlış RCS | aralık denetimi, reddetme, işaretleme |
| Kaba ağ | birkaç dB hata | ağ denetimi ve uyarı; adayları ince ağla yeniden çözme |
| Yakınsamayan çözüm | yanlış RCS | uyarım başına işaret ve uyarı |
| Bağımsız doğrulama yok | hatalar fark edilmeyebilir | rapor girdileri ve ağ özetleriyle yeniden üretilebilir |

## 8. Ne zaman tekrarlanır

Çözücü, derleme seçenekleri ya da kütüphaneler değiştiğinde ve her sürümden önce; rapor sürümle birlikte saklanır.
