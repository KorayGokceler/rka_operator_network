# Proje yazılım kalite planı (PSQP)

| Doküman kodu | PSQP |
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

Planın konu başlıkları AQAP-2210'un istediği konular gözetilerek seçilmiştir; madde madde eşleme yapılmamıştır. Bu belge
bir uygunluk ya da belge beyanı değildir; şirketin kalite yönetim sistemi belgesi yoktur.

## 1. Kapsam

Crest Studio yazılımının geliştirilmesi, doğrulanması, sürümlenmesi ve teslim sonrası sorunlarının yönetimi. Sözleşmeye
özgü istekler bu plana ek olarak yazılır.

## 2. Roller

| Rol | Sorumluluk | Ad |
|---|---|---|
| Ürün sahibi | kapsam, sürüm kararı, lisans | |
| Kalite sorumlusu | bu plan, kayıtlar, uygunsuzlukların kapatılması | |
| Yapılandırma sorumlusu | sürüm, temel çizgi, teslim kaydı ([CMP.md](CMP.md)) | |
| Geliştirici | tasarım, kod, test, belge | |
| İnceleyen | kod ve belge incelemesi; yazandan farklı bir kişi | |
| Test sorumlusu | test planı ve raporu ([STP.md](STP.md)) | |

Bir kişi birden çok rol taşıyabilir; yazan ile inceleyen aynı kişi olamaz. Rol adları doldurulmadan bu plan yürürlükte
sayılmaz.

## 3. Yaşam döngüsü

Kısa yinelemelerle, sürüm temelli:

1. **İstek ya da sorun kaydı** (GitHub issue, "Sorun bildirimi" formu).
2. **Gereksinim:** davranışı değiştiren iş için [requirements.csv](requirements.csv) satırı eklenir ya da güncellenir.
3. **Tasarım:** bileşen sınırını ya da bir sözleşmeyi değiştiren iş için [SDD.md](SDD.md), [IRS.md](IRS.md) ve ilgili
   sözleşme güncellenir.
4. **Kod ve test** ayrı bir dalda; her davranış değişikliğine bir test.
5. **İnceleme** (pull request) ve sürekli tümleştirme.
6. **Sürüm:** [CMP.md](CMP.md).

## 4. Belgeler

| Kod | Belge | Ne zaman güncellenir |
|---|---|---|
| SRS, RTM | gereksinimler ve izlenebilirlik | davranış değişince |
| SDD, IRS | tasarım ve arayüzler | bileşen ya da arayüz değişince |
| STP, STR | test planı ve raporu | plan: yöntem değişince; rapor: her sürümde |
| SVD | sürüm tanımı | her sürümde |
| DOĞRULAMA | sonuçların doğruluğu ve sınırları | çözücü ya da model değişince |
| SUM, KURULUM | kullanım ve kurulum | arayüz ya da kurulum değişince |

Her belge kod, revizyon, tarih, sürüm, durum, hazırlayan ve onaylayan alanlarını taşır. Onay alanını yalnız bir insan
doldurur.

## 5. İncelemeler

- Her değişiklik bir pull request ile gelir; şablondaki denetim listesi doldurulur.
- İnceleyen en azından şunları sorar: gereksinim bağlı mı; test davranışı gerçekten sınıyor mu; sonuçlar sayısal olarak
  değişiyor mu; güvenlik etkisi var mı; belge güncel mi.
- Sayısal çekirdek (`core/`), erişim ve ağ kodu, dosya okuyucular ve model yükleme yüksek riskli sayılır; bu alanlarda
  inceleme zorunludur ve inceleyen adı kayda geçer.
- İnceleme kaydı pull request'in kendisidir.

## 6. Test ve doğrulama

[STP.md](STP.md). Sürüm ölçütü: bütün gruplar aynı temiz commit üzerinde koşmuş ve geçmiş; atlanan testler gerekçesiyle
kabul edilmiş. Sayısal sonuçları değiştiren bir değişiklik ayrı bir commit olarak yapılır ve etkisi ölçülüp yazılır.

## 7. Geliştirme araçları ve üçüncü taraf bileşenler

CMake, C++17 derleyici, GoogleTest, Python, pytest, PyTorch, Node.js, vitest, ruff ve GitHub Actions. Üçüncü taraf
kitaplıkların bağımlılık dosyaları ve özetleri sürüm tanımında (SVD) kayda geçer. Lisans yükümlülükleri (özellikle GPL
lisanslı Gmsh) teslimattan önce değerlendirilir. Yeni bir bağımlılık, amacı ve lisansı yazılmadan eklenmez.

## 8. Yapay zeka destekli geliştirme

- Kod, test ve belge yapay zeka destekli araçlarla yazılabilir. Sorumluluk aracı kullanan ve değişikliği onaylayan
  insandadır.
- Böyle bir değişiklik, adı belli bir insan inceleyip onaylamadan ve testleri geçmeden ana dala alınmaz.
- Onay pull request üzerinde kayda geçer; commit mesajındaki araç satırları silinmez.
- Müşteriye ait veri, geometri, gizli bilgi ve erişim anahtarı, yazılı izin olmadan dış bir araca verilmez.
- **Bugünkü durum:** bu planın yürürlüğünden önceki değişikliklerin çoğu yapay zeka destekli araçlarla yapılmıştır ve
  bunlar için kayıtlı bir insan incelemesi yoktur. İlk sürümden önce yüksek riskli alanlar (bölüm 5) gözden geçirilip
  imzalanmalıdır.

## 9. Uygunsuzluk ve düzeltici faaliyet

| Şiddet | Tanım | Hedef |
|---|---|---|
| Kritik | yanlış RCS sonucu, veri kaybı, güvenlik açığı | teslimatı durdurur; hemen ele alınır |
| Büyük | bir ana işlev çalışmıyor, geçici çözüm yok | bir sonraki sürüm |
| Küçük | geçici çözümü olan sorun | planlanır |

Her sorun bir kayıttır: sürüm, adımlar, şiddet, kimin bulduğu, kök neden, düzeltici faaliyet, doğrulayan test.
Güvenlik sorunları herkese açık kayda yazılmaz; ürün sahibine doğrudan iletilir. Açık kalan sorunlar
[CHANGELOG.md](../../CHANGELOG.md) içinde "Bilinen sorunlar" olarak yayımlanır.

## 10. Kayıtlar

Sürüm başına: etiket, SVD, STR ve `test-results/`, inceleme kayıtları (pull request'ler), sorun kayıtları, teslim tutanağı.
En az sözleşme süresince saklanır.

## 11. Risk kaydı

| No | Risk | Olasılık | Etki | Önlem | Sahibi |
|---|---|---|---|---|---|
| R-01 | Müşteri Windows bilgisayarında kurulum başarısız olur | Orta | Yüksek | gösterimden önce gerçek bir bilgisayarda deneme | |
| R-02 | NVIDIA kartı ya da sürücüsüyle sorun | Orta | Orta | gerçek kartla deneme; işlemciyle çalışma yolu | |
| R-03 | Model, eğitildiği bölgenin dışında yanlış sonuç verir ve güvenilir sanılır | Orta | Yüksek | kullanım sınırlarını yazmak; çözücüyle doğrulama | |
| R-04 | Doğrulama kanıtı müşterinin problem sınıfını kapsamaz | Yüksek | Yüksek | müşteri geometrisiyle karşılaştırma planı ([DOGRULAMA.md](DOGRULAMA.md)) | |
| R-05 | İnsan incelemesi kaydı olmadığı için kod güven vermez | Yüksek | Yüksek | yüksek riskli alanların incelenip imzalanması | |
| R-06 | Lisans ve fikri hak belirsizliği (depoda lisans dosyası yok, GPL bileşen) | Yüksek | Yüksek | hukuk görüşü; teslim biçiminin belirlenmesi | |
| R-07 | Tek kişiye bağımlılık | Yüksek | Orta | belgeler, testler, ikinci bir geliştiricinin yetiştirilmesi | |
| R-08 | Bağımlılık sürümleri kilitli olmadığı için kurulum değişir | Orta | Orta | kilit dosyaları; sürümde paket listesi | |
| R-09 | Depo herkese açık; hassas bilgi yanlışlıkla yayımlanır | Orta | Yüksek | müşteri verisini depoya koymamak; gizlilik kararı | |
| R-10 | Büyük problemlerde bellek ya da süre beklentiyi karşılamaz | Orta | Orta | sözleşmeden önce müşterinin problem boyutuyla ölçüm | |
