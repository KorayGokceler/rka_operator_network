# Yapılandırma yönetimi planı (CMP)

| Doküman kodu | CMP |
|---|---|
| Revizyon | A |
| Tarih | 2026-12-30 |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | Ürün geliştirme ekibi |
| Onaylayan | |

| Revizyon | Tarih | Değişiklik |
|---|---|---|
| A | 2026-12-30 | İlk yazım |

Beş yapılandırma yönetimi işlevi (planlama, tanımlama, değişiklik denetimi, durum kaydı, denetim) esas alınmıştır.

## 1. Planlama

Sorumlu: yapılandırma sorumlusu ([PSQP.md](PSQP.md)). Araçlar: git, GitHub, GitHub Actions, `tools/release/`.

## 2. Yapılandırma öğeleri ve tanımlama

| Öğe | Kimlik |
|---|---|
| Kaynak kod (çözücü, sunucu, arayüz, model, masaüstü, kurulum) | git commit; sürüm numarası `VERSION` |
| Sözleşmeler: çözücü komut satırı, sonuç dosyası, veri seti, REST API, fizik tanımları (`docs/contracts/`, `docs/CONVENTIONS.md`) | commit; veri dosyalarında `format_version` |
| Eğitilmiş modeller | dosya SHA-256 özeti, eğitim ayarı ve kullanılan veri setinin özeti |
| Veri setleri | dosya SHA-256 özeti, üretici sürümü |
| Konteyner imajı ve Windows kurucusu | sürüm numarası, dosya SHA-256 özeti, `pip freeze` listesi |
| Belgeler | belge kodu ve revizyonu |

Model ve veri seti dosyaları depoda tutulmaz; teslim edilenlerin özetleri teslim tutanağına yazılır.

Sürüm numarası `X.Y.Z`: uyumsuz bir sözleşme değişikliğinde X, yeni işlevde Y, yalnız düzeltmede Z artar. 1.0.0 öncesinde
uyumsuz değişiklik Y ile de yapılabilir ve CHANGELOG'da yazılır.

## 3. Temel çizgi

Bir temel çizgi (baseline) = **imzalı git etiketi `vX.Y.Z` + sürüm tanımı (SVD) + test raporu (STR)**. Etiket, ancak o
commit üzerinde testler koşup rapor üretildikten sonra konur; konan etiket taşınmaz ve silinmez.

Sürüm adımları:

1. `VERSION` ve `CHANGELOG.md` güncellenir; `python tools/release/check_trace.py` koşulur.
2. Temiz bir kopyada testler koşulur: `python3 tools/run_tests.py ...` ([STP.md](STP.md)).
3. `python3 tools/release/make_str.py test-results --out release/STR.md`
4. `python3 tools/release/make_svd.py --out release --solver <rka_solve> --pip-freeze`
5. Onaylayan kişi SVD ve STR'yi inceler, imzalı etiketi koyar, kayıtları saklar.

## 4. Değişiklik denetimi

- Ana dala yalnız pull request ile girilir; en az bir insan onayı ve geçen sürekli tümleştirme gerekir. Bu kuralın GitHub
  dal koruması ile zorlanması ürün sahibinin yapacağı bir ayardır ve **henüz yapılmamıştır**.
- Her değişiklik bir konuyu taşır; commit mesajı ne yapıldığını ve nedenini kısa yazar.
- Temel çizgideki bir sürüme düzeltme, o etiketten açılan bir dalda yapılır ve yeni bir sürüm numarası alır.
- Sözleşme değişikliği, sözleşme belgesini ve okuyan/yazan bütün tarafların testlerini aynı pull request'te günceller.

## 5. Durum kaydı

`CHANGELOG.md` (sürümdeki değişiklikler ve bilinen sorunlar), GitHub issue ve pull request kayıtları, SVD (teslimatın
içeriği). Müşteriye hangi sürümün ne zaman, hangi SVD ile verildiği teslim tutanağında tutulur.

## 6. Denetimler

**İşlevsel denetim (teslimattan önce):**

- [ ] Sürümdeki her gereksinimin durumu `requirements.csv` içinde güncel
- [ ] `KALDI` gösteren gereksinim yok; `eksik` ve `koşulmadı` olanlar gerekçelendirildi
- [ ] Müşteri kabul testi ([STP.md](STP.md), Ek A) kuru koşuldu
- [ ] Bilinen sorunlar listesi güncel

**Fiziksel denetim:**

- [ ] Teslim edilen dosyaların SHA-256 özetleri SVD ve teslim tutanağıyla aynı
- [ ] Arayüzün gösterdiği sürüm numarası SVD ile aynı
- [ ] SVD'de "kaydedilmemiş değişiklik: yok"
- [ ] Belge revizyonları teslim listesiyle aynı

| Denetimi yapan | Tarih | Sonuç | İmza |
|---|---|---|---|
| | | | |
