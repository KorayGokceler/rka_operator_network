# Crest Studio — web arayüzü

Crest Physics'in web arayüzü (Vite + React 18 + TypeScript strict): PEC hedefler için 3B tam dalga RCS
çözücüsünün geometri / analiz kurulumu / iş izleme / sonuç, veri seti, eğitim ve canlı demo ekranları.
Arayüz Türkçe ve İngilizcedir (sağ üstteki menü: dil, tema, sunucu bilgisi).

Stack: React Router (HashRouter), zustand (UI/tercihler), TanStack Query (REST önbelleği),
three.js (`@react-three/fiber` + `drei`), Plotly (`plotly.js-dist-min`, ilk kullanımda tembel yüklenir),
Vitest + Testing Library, ESLint.

## Çalıştırma

```bash
cd frontend
npm install

npm run dev            # http://localhost:5173 ; /api (HTTP + WebSocket) -> http://localhost:8000
npm run dev:mock       # = VITE_MOCK=1 vite  -> backend gerekmez, tarayıcı içi sahte API
npm run build          # tsc + vite build -> frontend/dist (backend "/" altında sunar)
npm run preview        # build çıktısını yerel sunucuda dene
npm run lint           # ESLint
npm test               # Vitest (birim + bileşen testleri)
```

Gerçek backend ile (depo kökünden):

```bash
PYTHONPATH=python:. python3 -m uvicorn backend.app.main:app --port 8000   # veya backend/run.sh
cd frontend && npm run dev
```

Üretimde `npm run build` sonrası backend `frontend/dist` klasörünü `/` altında sunar. Yönlendirme
`HashRouter` ile yapıldığı için backend'de SPA fallback'i gerekmez (`/#/isler/j_ab12`). API adresleri
göreli (`/api/...`) olduğundan ek ayar gerekmez.

## Marka

Şirket ve ürün adı yalnız `src/lib/brand.ts` içindedir (`BRAND.company`, `BRAND.product`); sayfa başlığı, üst çubuk
ve PNG dışa aktarımı buradan okur. Logo: `src/components/Brand.tsx` (`CrestMark`, `BrandLogo`; gri geçiş, tepe
koyu, etekler açık: `--logo-crest` / `--logo-foot`) ve aynı çizimle `public/favicon.svg`. Yazı tipi IBM Plex Sans paketle gelir
(`@fontsource/ibm-plex-sans`, CDN yok). Depodaki `rka_*` kod, paket, komut, ortam değişkeni ve `localStorage`
anahtarı adları bilerek değiştirilmedi.

## Ekran düzeni

Her sayfa `src/components/Shell.tsx` içindeki aynı çerçeveyi kullanır; bir denetimin tek bir yeri vardır:

* **Sol çekmece** (`Workspace` + `Section`): ayarlar. Bölümler kapalıyken geçerli değerini gösterir, aynı anda biri açıktır.
  Altta sayfanın tek ana düğmesi durur.
* **Sahne**: gövde ya da tablo. Üzerinde yalnız başlık, renk ölçeği ve sağ üstte menüler bulunur.
* **Alt çekmece** (`Dock`): grafik; kapalıyken okunan değeri göstermeyi sürdürür.
* **Menü** (`Menu`): görünüm seçenekleri ve dışa aktarma.

Sayfa, çekmece, grafik ve 3B sahne aynı zemini paylaşır (`--bg`, `src/three/palette.ts`). Renk veriye aittir; arayüzde
tek vurgu rengi (`--accent`) seçili yönü, bağlantıları ve odağı gösterir. Akım renk haritası bütün sayfalarda ortaktır.

## Diller (TR / EN)

* Metinler `src/i18n/tr.ts` ve `src/i18n/en.ts` sözlüklerindedir. `tr.ts` tipi belirler (`Strings`); bir anahtar
  `en.ts` içinde eksikse `tsc` hata verir.
* **Yeni metin eklemek**: anahtarı iki dosyaya da yazın, bileşende `const i18n = useT();` ile okuyun
  (`i18n.jobs.title`). Bileşen dışındaki yardımcılar `getT()` çağırır; modül düzeyinde sabite atamayın, yoksa dil
  değişince güncellenmez. `useMemo` içinde kullanıyorsanız `i18n`'i bağımlılıklara ekleyin.
* **Backend ve çözücü metinleri** Türkçe gelir ve gösterilirken `bt(metin)` ile çevrilir; kurallar
  `src/i18n/backend.ts` içindedir (`['İş bulunamadı: {}', 'Job not found: {}']`). Kuralı olmayan metin olduğu gibi
  gösterilir. Backend'e yeni bir mesaj eklenince buraya da bir satır ekleyin.
* Seçim `localStorage` `crest.lang` anahtarında saklanır; kayıt yoksa tarayıcı dili kullanılır (Türkçe → TR, diğer → EN).

## Mock modu (`VITE_MOCK=1`)

`src/api/mock/` tüm REST + WebSocket sözleşmesini tarayıcı içinde taklit eder
(`docs/contracts/rest_api.md`, `solver_cli.md`). `src/api/client.ts` tek API girişidir; mock,
`setTransport({fetch, createSocket})` ile bunun altına takılır (üretim paketine girmez).

* Geometri üretimi: icosphere (küre), plaka, küp, silindir, ogive, çift ogive, badem, koni-küre
  (JS ile üretilir, 1.3M üçgene kadar); `.obj` ve `.stl` yükleme.
* Hazır veriler: küre (bistatik, Mie), plaka (monostatik, PO benzeri sinc deseni, 2184 uyarım),
  çalışan bir iş (362 uyarım, ~75 sn boyunca WebSocket ile akar), başarısız bir iş.
* Yeni işler gerçek zamanlı olarak olay üretir (`mesh → setup → stage/progress → iteration →
  excitation_done → done`); WebSocket bağlanınca geçmiş olaylar tekrar oynatılır, sonra canlı akar.
  İş iptali (DELETE) çalışan işi `cancelled` yapar.
* Sonuçlar: RCS (Mie / analitik görünümlü), yüzey akımı |J| (PO benzeri), yakınsama geçmişleri.

## Dizin yapısı

```
frontend/
  src/
    api/            types.ts (sözleşme tipleri), client.ts (tek tipli istemci + WS yeniden bağlanma),
                    hooks.ts (TanStack Query), useJobStream.ts (WS -> durum, rAF ile toplu),
                    mock/ (server.ts router+WS, jobs.ts olay zaman çizelgesi, meshgen.ts, physics.ts)
    lib/            angles.ts (tarama açılımı, i_angle/excitation sırası), rcs.ts (dBsm), mie.ts,
                    colormap.ts (jet/viridis, doğrusal/dB), jobForm.ts, jobStream.ts (olay indirgeyici),
                    rcsSeries.ts (seriler, CSV, fark), format.ts
    three/          Scene3D (kamera, ışık, gizmo), MeshObjects (indeksli ağ, tel kafes, kenarlar,
                    üçgen başına renkli ağ), SetupPreview (ok önizlemesi), RcsLobe (3B RCS deseni)
    charts/         PlotlyChart (tembel yükleme, tema, PNG dışa aktarım)
    components/     Layout/Header, ui.tsx (form/rozet/sekme), GeometryViewer, EstimatePanel, ...
    pages/          GeometryPage, JobSetupPage, JobsPage, JobDetailPage, ResultsPage (+ results/*Tab)
    i18n/           tr.ts, en.ts (metinler), backend.ts (backend metinlerinin çevirisi), lang.ts (dil seçimi)
    store/ui.ts     tema, toast, kalıcı tercihler (seçili geometri, frekans)
  scripts/          Playwright betikleri (screenshots.cjs, smoke.cjs, real.cjs)
  screenshots/      mock modunda alınmış ekran görüntüleri (1440x900)
```

## Notlar

* **Büyük ağlar**: ağ `mesh.bin` (varsa) ile `Float32Array/Uint32Array` olarak alınır ve doğrudan
  indeksli `BufferGeometry`'ye bağlanır (`computeVertexNormals`); üçgen başına React nesnesi yoktur.
  1.3M üçgen mock ile denendi. >500k üçgende antialias kapanır; kenar çizimi >400k üçgende devre dışıdır.
  Yüzey akımı görünümü üçgen başına renk için indekssiz (3 köşe/üçgen) geometri kullanır.
* **Eksenler**: kamera `up = +z`; sağ alttaki gizmo x/y/z etiketlidir.
* **Açı taramaları**: `src/lib/angles.ts` solver_cli.md ile aynıdır (bitiş dahil, kayan nokta toleranslı,
  `i_angle = i_phi * n_theta + i_theta`, `excitation = i_angle * n_pol + i_pol`).
* **Polarizasyon etiketi**: σ_pq için p = alıcı, q = verici (`θφ` = alıcı θ, verici φ).
* **Tema**: koyu/açık, `localStorage`'da saklanır.

## Ekran görüntülerini yeniden üretme

```bash
VITE_MOCK=1 npm run dev &           # port 5173
node scripts/screenshots.cjs        # frontend/screenshots/*.png
node scripts/smoke.cjs              # tıkla-geç duman testi (mock)
node scripts/real.cjs               # gerçek backend ile (dev sunucusu :5174, backend :8000)
```
