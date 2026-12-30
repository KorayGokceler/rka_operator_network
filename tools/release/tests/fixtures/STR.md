# Yazılım test raporu (STR)

| Doküman kodu | STR |
|---|---|
| Ürün sürümü | 9.9.9 |
| Commit | 0123456 |
| Durum | Taslak, onaylanmadı |
| Hazırlayan | `tools/release/make_str.py` (test sonuç dosyalarından üretilir) |
| Onaylayan | |

## Test grupları

| Grup | Tarih (UTC) | Makine | Durum | Geçen | Kalan | Atlanan |
|---|---|---|---|---|---|---|
| backend | 2026-01-02T03:04:05Z | Linux x86_64, 4 CPU, Python 3.13.0 | KALDI | 2 | 1 | 0 |
| frontend | 2026-01-02T03:04:05Z | Linux x86_64, 4 CPU, Python 3.13.0 | geçti | 1 | 0 | 0 |
| python | 2026-01-02T03:04:05Z | Linux x86_64, 4 CPU, Python 3.13.0 | geçti | 1 | 0 | 1 |

Bu raporda sonucu olmayan gruplar (koşulmadı sayılır): backend-real, surrogate, rka, desktop, release, integration, cpp.

## Gereksinimler

`geçti`: bağlı testlerin hepsi koştu ve geçti. `eksik`: bir kısmı atlandı ya da koşulmadı. `KALDI`: en az
bir test başarısız. Gereksinim durumu (`karşılandı` vb.) requirements.csv'den alınır.

Toplam: 1 KALDI, 1 eksik, 1 geçti, 1 koşulmadı, 1 test yok.

| Kimlik | Gereksinim | Durum | Bu koşuda |
|---|---|---|---|
| AAA-01 | Passing | karşılandı | geçti |
| AAA-02 | Failing | karşılandı | KALDI |
| AAA-03 | Partly skipped | kısmen | eksik |
| AAA-04 | Not run | karşılandı | koşulmadı |
| AAA-05 | Nothing | doğrulanmadı | test yok |

## Başarısız testler

- backend: `backend.tests.test_one :: test_bad`

## Atlanan testler

- python: `tests.test_two :: test_b` (needs gmsh)
