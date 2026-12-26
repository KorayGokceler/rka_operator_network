/* End-to-end check against the real backend: dev server without mock on :5174 (proxy -> :8000). */
const { chromium } = require('playwright');
const path = require('path');
const BASE = process.env.BASE_URL || 'http://localhost:5174/';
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
  page.on('response', (r) => { if (r.status() >= 400 && r.url().includes('/api/')) problems.push(`HTTP ${r.status()} ${r.url()}`); });
  page.on('dialog', (d) => d.accept());
  const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) process.exitCode = 1; };

  /** opens a section of the left drawer */
  const section = async (title) => {
    const h = page.locator('.sec-head', { has: page.locator('.sec-title', { hasText: new RegExp('^' + title + '$') }) });
    if ((await h.getAttribute('aria-expanded')) !== 'true') await h.click();
  };

  await page.goto(BASE + '#/geometri');
  await page.getByTestId('prefs').click();
  console.log('server:', (await page.locator('.menu-note').first().innerText()).replace(/\n/g, ' | '));
  await page.keyboard.press('Escape');
  await section('Yeni şekil');
  await page.waitForTimeout(1000);
  await page.fill('input[aria-label="Kenar uzunluğu"]', '0.15');
  await page.getByRole('button', { name: 'Geometri oluştur' }).click();
  await page.waitForSelector('[data-testid="geometry-item"]', { timeout: 60000 });
  await section('Ağ yeterliliği');
  await page.waitForSelector('[data-testid="estimate"]', { timeout: 20000 });
  await page.waitForTimeout(2500);
  ok(true, 'sphere generated: ' + (await page.locator('[data-testid="geometry-item"]').first().innerText()).replace(/\n/g, ' | '));
  await page.screenshot({ path: path.join(OUT, 'real-1-geometry.png') });

  await page.getByRole('link', { name: 'Analiz', exact: true }).click();
  await page.waitForSelector('[data-testid="n-excitations"]');
  await section('Uyarım');
  // theta 0..180 step 10
  await page.fill('input[aria-label="Gelme θ (°) Adım"]', '10');
  await page.waitForTimeout(500);
  console.log('excitations:', await page.getByTestId('n-excitations').innerText());
  await page.getByRole('button', { name: 'Analizi başlat' }).click();
  await page.waitForSelector('[data-testid="stepper"]', { timeout: 15000 });
  await page.waitForFunction(() => document.querySelector('[data-testid="ws-state"]')?.textContent?.includes('Canlı'), null, { timeout: 15000 }).catch(() => console.log('ws not live (may have closed after quick finish)'));
  await page.screenshot({ path: path.join(OUT, 'real-2-job.png') });
  await page.waitForSelector('.badge.completed', { timeout: 120000 });
  ok(true, 'job completed');
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(OUT, 'real-3-job-done.png') });
  await page.getByRole('button', { name: /Sonuçları aç/ }).click();
  await page.waitForSelector('[data-testid="rcs-chart"][data-ready="1"]', { timeout: 30000 });
  await page.waitForTimeout(1000);
  await section('Referans ekle');
  await page.getByText('Mie (PEC küre)').click();
  await page.waitForSelector('[data-testid="diff-chart"][data-ready="1"]', { timeout: 15000 }).catch(() => console.log('diff chart not shown'));
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(OUT, 'real-4-results.png') });
  for (const [tab, wait] of [['Yüzey akımı', '[data-testid="colorbar"]'], ['3B RCS deseni', '[data-testid="colorbar"], .empty'], ['Yakınsama', '[data-testid="conv-iters"][data-ready="1"], [data-testid="conv-direct"]']]) {
    await page.getByRole('tab', { name: tab }).click();
    await page.waitForSelector(wait, { timeout: 20000 }).catch(() => console.log('timeout waiting on tab ' + tab));
    await page.waitForTimeout(1800);
    await page.screenshot({ path: path.join(OUT, 'real-5-' + tab.replace(/\W/g, '') + '.png') });
  }
  console.log(problems.length ? 'CONSOLE/HTTP PROBLEMS:\n' + problems.join('\n') : 'no console/HTTP problems');
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
