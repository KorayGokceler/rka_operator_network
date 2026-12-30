# Crest Studio

Mükemmel iletken (PEC) cisimlerin radar kesit alanını (RCS) hesaplayan mühendislik aracı: RWG tabanlı moment yöntemi
(EFIE / MFIE / CFIE) ve MLFMA çözücüsü, bu çözücünün sonuçlarından eğitilen bir tahmin modeli, tasarım araması ve
Türkçe / İngilizce arayüz (tarayıcı ya da masaüstü uygulaması).

Sürüm: [`VERSION`](VERSION) · Değişiklikler ve bilinen sorunlar: [CHANGELOG.md](CHANGELOG.md)

**Durum.** 0.2.0 henüz yayımlanmadı. Windows bilgisayarı, NVIDIA kartı, kiralık sunucu ve küme üzerinde kurulum
denenmedi ([ayrıntı](docs/KURULUM.md)). Ürün bir analiz aracıdır; sonuçları bir güvenlik ya da kabul kararının tek
dayanağı yapmayın.

## Belgeler

| Ne arıyorsunuz | Belge |
|---|---|
| Kurulum (Windows uygulaması, konteyner, GPU sunucusu) | [docs/KURULUM.md](docs/KURULUM.md) |
| Kullanım kılavuzu | [docs/KULLANIM_KILAVUZU.md](docs/KULLANIM_KILAVUZU.md) |
| Kendi veri setinizi hazırlama | [docs/VERI_SETI_HAZIRLAMA.md](docs/VERI_SETI_HAZIRLAMA.md) |
| Fizik tanımları ve arayüz sözleşmeleri | [docs/CONVENTIONS.md](docs/CONVENTIONS.md), [docs/contracts/](docs/contracts/) |
| Gereksinim, tasarım, test, sürüm ve kalite belgeleri | [docs/muhendislik/README.md](docs/muhendislik/README.md) |
| Sonuçların doğruluğu ve sınırları | [docs/muhendislik/DOGRULAMA.md](docs/muhendislik/DOGRULAMA.md) |

Belgeler yazılım yaşam döngüsü ve savunma sanayii belge düzenleriyle **uyumlu olacak biçimde yazılmaya
başlanmıştır**; herhangi bir standarda uygunluk ya da belge beyanı yoktur.

## Geliştirme

Katkı kuralları: [CONTRIBUTING.md](CONTRIBUTING.md). Ubuntu üzerinde kaynaktan derleme:

```bash
sudo apt-get install cmake g++ libeigen3-dev libhdf5-dev nlohmann-json3-dev libgtest-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
pip install -e python -r backend/requirements.txt
(cd frontend && npm ci && npm run build)
backend/run.sh   # http://localhost:8000
python3 tools/run_tests.py
```

Geliştirme ve araştırma çalışmaları için Colab not defteri:
[notebooks/rka_colab.ipynb](notebooks/rka_colab.ipynb)
([Colab'da aç](https://colab.research.google.com/github/koraygokceler/rka_operator_network/blob/claude/relaxed-dirac-jdbuzu/notebooks/rka_colab.ipynb)).

Büyük problem ölçümü: 1 004 670 bilinmeyenli PEC küre, 4 çekirdek, 141 s ve 7,2 GB; tek bir koşu, Aralık 2026 başı
([core/mlfma/README.md](core/mlfma/README.md)).
