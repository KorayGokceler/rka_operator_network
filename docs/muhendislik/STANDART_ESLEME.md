Uygunluk veya belge beyanı değildir.

# Ölçüt, kanıt, açık

| Doküman kodu | - |
|---|---|
| Revizyon | A |
| Tarih | 2026-12-30 |
| Ürün sürümü | 0.2.0 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | Ürün geliştirme ekibi |
| Onaylayan | |

Ölçütler, savunma sanayii tedarikçi değerlendirmelerinin yazılım başlığında sorulan konulardan özetlenmiştir. Standart
ve şartname metinleri bu çalışmada açılıp okunmamıştır; madde numarası verilmez. Bir müşteriye karşı kullanmadan önce
asıl metinlerle karşılaştırılmalıdır. Şirketin ISO 9001, ISO/IEC 27001, AQAP, CMMI ya da EYDEP belgesi yoktur.

| Ölçüt | Kanıt | Açık |
|---|---|---|
| Proje, kalite ve yapılandırma planı, risk kaydı | [PSQP.md](PSQP.md), [CMP.md](CMP.md) | roller boş; onay yok; uygulama kaydı yok |
| Gereksinim yönetimi ve iki yönlü izlenebilirlik | [requirements.csv](requirements.csv), [RTM.md](RTM.md), `tools/release/check_trace.py` | gereksinimler sonradan yazıldı; müşteri gereksinimi bağlı değil |
| Gereksinim ve tasarım belgeleri | [SRS.md](SRS.md), [SDD.md](SDD.md), [IRS.md](IRS.md), `docs/contracts/` | gözden geçirme ve onay yok |
| Kodlama kuralı ve kod incelemesi | [PSQP.md](PSQP.md) bölüm 5 ve 8, pull request şablonu | geçmiş değişikliklerin inceleme kaydı yok; dal koruması ayarlanmadı |
| Test belgeleri ve hata analizi | [STP.md](STP.md), test raporu üreteci, [CHANGELOG.md](../../CHANGELOG.md) "Bilinen sorunlar" | sürüm için onaylı test raporu yok; hata göstergeleri tutulmuyor |
| Yapılandırma öğeleri, sürüm takibi, değişiklik kanıtı | `VERSION`, [CMP.md](CMP.md), `tools/release/make_svd.py` | imzalı etiket ve temel çizgi yok; denetim yapılmadı |
| Müşteri kabul testi | [STP.md](STP.md) Ek A | müşteriyle koşulmadı |
| Doğruluk kanıtı | [DOGRULAMA.md](DOGRULAMA.md) | bağımsız doğrulama yok; ölçüm verisi sınırlı |
| Kullanım belgeleri | [KULLANIM_KILAVUZU.md](../KULLANIM_KILAVUZU.md), [KURULUM.md](../KURULUM.md) | ekran görüntüsü yok; kullanıcıyla denenmedi |
| Düzeltici faaliyet, iç denetim, müşteri memnuniyeti | - | şirket süreci; depo ile sağlanamaz |
| Lisans ve üçüncü taraf bileşenler | sürüm tanımındaki bağımlılık listesi | lisans dosyası ve lisans kararı yok |
