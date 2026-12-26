/* Visual check in mock mode. Usage: VITE_MOCK=1 npm run dev  (port 5173), then: node scripts/screenshots.cjs */
const { chromium } = require('playwright');
const path = require('path');

const BASE = process.env.BASE_URL || 'http://localhost:5173/';
const OUT = process.env.OUT_DIR || path.join(__dirname, '..', 'screenshots');

(async () => {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1, locale: 'tr-TR' });
  const problems = [];
  page.on('console', (m) => {
    const t = m.text();
    if (m.type() === 'error' || (m.type() === 'warning' && !/GL Driver|React Router Future|GPU stall/.test(t))) problems.push(`${m.type()}: ${t}`);
  });
  page.on('pageerror', (e) => problems.push('PAGEERROR: ' + e.message));

  const shot = async (name, wait = 1500) => {
    await page.waitForTimeout(wait);
    await page.screenshot({ path: path.join(OUT, name + '.png') });
    console.log('saved', name);
  };
  /** opens a section of the left drawer */
  const section = async (title) => {
    const h = page.locator('.sec-head', { has: page.locator('.sec-title', { hasText: new RegExp('^' + title + '$') }) });
    if ((await h.getAttribute('aria-expanded')) !== 'true') await h.click();
  };
  const plotReady = () => page.waitForSelector('[data-ready="1"]', { timeout: 20000 });

  await page.goto(BASE + '#/geometri');
  await page.waitForSelector('[data-testid="geometry-item"]');
  await page.getByText('Küre r=1 m').first().click();
  await section('Ağ yeterliliği');
  await page.waitForSelector('[data-testid="estimate"]');
  await shot('01-geometri', 2500);

  await page.getByRole('link', { name: 'Analiz', exact: true }).click();
  await page.waitForSelector('[data-testid="n-excitations"]');
  await shot('02-analiz-kurulumu', 2500);

  await page.locator('.nav').getByRole('link', { name: 'Sonuçlar' }).click();
  await page.waitForSelector('[data-testid="job-row"]');
  await shot('03-isler', 800);

  // running job detail (the seeded "Küre monostatik tarama")
  await page.getByText('Küre monostatik tarama').first().click();
  await page.waitForSelector('[data-testid="live-residual"]', { timeout: 30000 });
  await page.waitForTimeout(9000);
  await shot('04-is-detay-canli', 500);

  // results: bistatic sphere with Mie reference
  await page.locator('.nav').getByRole('link', { name: 'Sonuçlar' }).click();
  await page.locator('[data-testid="job-row"]', { hasText: 'Küre bistatik' }).click();
  await page.waitForSelector('[data-testid="rcs-chart"]');
  await section('Referans ekle');
  await page.waitForTimeout(1200);
  await page.getByText('Mie (PEC küre)').click();
  await plotReady();
  await page.waitForSelector('[data-testid="diff-chart"]');
  await page.waitForTimeout(1500);
  await page.mouse.move(700, 430);
  await shot('05-sonuc-rka', 1500);

  await page.getByRole('tab', { name: 'Yüzey akımı' }).click();
  await page.waitForSelector('[data-testid="colorbar"]', { timeout: 15000 });
  await shot('06-yuzey-akimi', 2500);

  await section('Analiz');
  await page.selectOption('select[aria-label="Sonuç görmek için tamamlanmış bir iş seçin"]', { label: 'Plaka monostatik 1 GHz' });
  await page.waitForTimeout(800);
  await page.getByRole('tab', { name: '3B RCS deseni' }).click();
  await page.waitForSelector('[data-testid="colorbar"]', { timeout: 30000 });
  await shot('07-rka-deseni-3b', 3000);

  await page.getByRole('tab', { name: 'Yakınsama' }).click();
  await page.waitForSelector('[data-testid="conv-iters"][data-ready="1"]', { timeout: 20000 });
  await shot('08-yakinsama', 1500);

  console.log(problems.length ? 'CONSOLE PROBLEMS:\n' + problems.join('\n') : 'no console problems');
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
