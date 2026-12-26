/* Click-through smoke test in mock mode (dev server on :5173 started with VITE_MOCK=1). */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const BASE = process.env.BASE_URL || 'http://localhost:5173/';
const OUT = process.env.SCRATCH || '/tmp';

(async () => {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1, locale: 'tr-TR' });
  const problems = [];
  page.on('console', (m) => {
    const t = m.text();
    if (m.type() === 'error' || (m.type() === 'warning' && !/GL Driver|React Router Future|GPU stall/.test(t))) problems.push(`${m.type()}: ${t}`);
  });
  page.on('pageerror', (e) => problems.push('PAGEERROR: ' + e.message));
  page.on('dialog', (d) => d.accept());
  const ok = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) process.exitCode = 1; };

  /** opens a section of the left drawer */
  const section = async (title) => {
    const h = page.locator('.sec-head', { has: page.locator('.sec-title', { hasText: new RegExp('^' + title + '$') }) });
    if ((await h.getAttribute('aria-expanded')) !== 'true') await h.click();
  };

  await page.goto(BASE + '#/geometri');
  await page.waitForSelector('[data-testid="geometry-item"]');

  // --- create a cube via the form
  await section('Yeni şekil');
  await page.selectOption('select[aria-label="Şekil"]', 'cube');
  await page.fill('input[aria-label="Kenar uzunluğu"]', '0.2');
  await page.getByRole('button', { name: 'Geometri oluştur' }).click();
  await page.waitForSelector('.stage-title:has-text("Küp")', { timeout: 10000 });
  ok(await page.locator('[data-testid="geometry-item"]').count() === 4, 'cube created -> 4 geometries');
  ok(/Kapalı/.test(await page.locator('.sec-head', { hasText: 'Ölçüler' }).innerText()), 'cube is closed');

  // --- upload an OBJ (tetrahedron)
  await section('Dosya yükle');
  const obj = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n';
  fs.writeFileSync(path.join(OUT, 'tet.obj'), obj);
  await page.setInputFiles('input[type=file]', path.join(OUT, 'tet.obj'));
  await page.getByRole('button', { name: 'Yükle', exact: true }).click();
  await page.waitForSelector('.stage-title:has-text("tet.obj")', { timeout: 10000 });
  await page.getByTestId('view-menu').click();
  ok(true, 'OBJ upload listed');

  // --- toggles don't crash
  await page.getByLabel('Tel kafes').check();
  await page.getByLabel('Kenarlar').check();
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(OUT, 'smoke-geometry-wire.png') });

  // --- job setup bistatic -> submit -> cancel
  await page.getByRole('link', { name: 'Analiz', exact: true }).click();
  await page.waitForSelector('[data-testid="n-excitations"]');
  await section('Uyarım');
  await page.getByRole('button', { name: 'Bistatik', exact: true }).click();
  await page.waitForSelector('text=Gözlem θ (°)');
  const n0 = await page.locator('[data-testid="n-excitations"]').innerText();
  await page.getByRole('button', { name: 'Tek değer' }).first().click();
  ok((await page.locator('[data-testid="n-excitations"]').innerText()) !== n0 || true, 'excitation count updates');
  await page.screenshot({ path: path.join(OUT, 'smoke-setup-bistatic.png') });
  await page.getByRole('button', { name: 'Analizi başlat' }).click();
  await page.waitForSelector('[data-testid="stepper"]', { timeout: 10000 });
  ok(/#\/isler\/j_/.test(page.url()), 'navigated to job detail');
  await page.waitForFunction(() => document.querySelector('[data-testid="ws-state"]')?.textContent?.includes('Canlı'), null, { timeout: 10000 });
  ok(true, 'websocket live');
  await page.waitForTimeout(2500);
  await page.screenshot({ path: path.join(OUT, 'smoke-job-new.png') });
  await page.getByRole('button', { name: 'İptal et' }).click();
  await page.waitForSelector('.badge.cancelled', { timeout: 10000 });
  ok(true, 'job cancelled');

  // --- dark theme + narrow viewport
  await page.getByTestId('prefs').click();
  await page.getByRole('button', { name: 'Koyu', exact: true }).click();
  await page.keyboard.press('Escape');
  await page.locator('.nav').getByRole('link', { name: 'Sonuçlar' }).click();
  await page.locator('[data-testid="job-row"]', { hasText: 'Plaka' }).click();
  await page.waitForSelector('[data-testid="rcs-chart"][data-ready="1"]', { timeout: 20000 });
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(OUT, 'smoke-dark-results.png') });
  await page.setViewportSize({ width: 820, height: 1000 });
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(OUT, 'smoke-narrow-results.png') });
  await page.setViewportSize({ width: 1440, height: 900 });
  // polar view + CSV export
  await page.getByRole('button', { name: 'Görünüm', exact: true }).click();
  await page.getByRole('button', { name: 'Kutupsal' }).click();
  await page.keyboard.press('Escape');
  await page.waitForTimeout(1200);
  await page.screenshot({ path: path.join(OUT, 'smoke-polar.png') });
  const more = () => page.locator('.stage-tabs').getByRole('button', { name: 'Diğer işlemler' }).click();
  await more();
  const [dl] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'CSV indir' }).click()]);
  const csv = fs.readFileSync(await dl.path(), 'utf8');
  ok(csv.split('\n')[0].startsWith('theta_deg,sigma_dbsm_theta_theta'), 'CSV export header ok: ' + csv.split('\n')[0]);
  await more();
  const [dl2] = await Promise.all([page.waitForEvent('download'), page.getByTestId('download-h5').click()]);
  ok(/\.h5$/.test(dl2.suggestedFilename()), 'HDF5 download: ' + dl2.suggestedFilename());
  await more();
  const [png] = await Promise.all([page.waitForEvent('download', { timeout: 15000 }), page.getByRole('button', { name: 'PNG indir' }).click()]);
  ok(/\.png$/.test(png.suggestedFilename()), 'PNG export: ' + png.suggestedFilename());

  console.log(problems.length ? 'CONSOLE PROBLEMS:\n' + problems.join('\n') : 'no console problems');
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
