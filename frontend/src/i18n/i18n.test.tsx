import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { bt, DICTIONARIES, getT, LANGS, syncHtmlLang, useLang } from '.';
import { BACKEND_RULES, translateBackend } from './backend';
import { detectLang, LANG_KEY } from './lang';
import { BRAND, BRAND_TITLE } from '../lib/brand';
import { formatDateTime, formatDuration } from '../lib/format';
import { formatPercent } from '../lib/training';
import { Layout } from '../components/Layout';
import { setTransport } from '../api/client';
import { createMockTransport } from '../api/mock/server';

const TURKISH = /[çğıöşüÇĞİÖŞÜ]/;

/** path -> text of every string; functions are called with plain arguments (numbers also fit where text is expected) */
function leaves(x: unknown, path = ''): [string, string][] {
  if (typeof x === 'string') return [[path, x]];
  if (typeof x === 'function') return [[`${path}()`, String((x as (...a: unknown[]) => unknown)(...Array(x.length).fill(3)))]];
  if (x && typeof x === 'object') return Object.entries(x).flatMap(([k, v]) => leaves(v, path ? `${path}.${k}` : k));
  throw new Error(`unexpected value at ${path}: ${String(x)}`);
}

afterEach(() => {
  cleanup();
  act(() => useLang.getState().setLang('tr'));
});

describe('dictionaries', () => {
  const tr = leaves(DICTIONARIES.tr);
  const en = leaves(DICTIONARIES.en);

  it('have the same keys', () => {
    expect(en.map(([k]) => k).sort()).toEqual(tr.map(([k]) => k).sort());
    expect(en.length).toBeGreaterThan(400);
  });

  it('have no empty strings', () => {
    expect([...tr, ...en].filter(([, v]) => !v.trim() || v.includes('undefined'))).toEqual([]);
  });

  it('have no Turkish letters in the English texts', () => {
    expect(en.filter(([, v]) => TURKISH.test(v))).toEqual([]);
  });

  it('do not contain the old product name', () => {
    expect([...tr, ...en].filter(([, v]) => /RKA(?!_)/.test(v))).toEqual([]);
  });
});

describe('backend texts', () => {
  it('has English templates with the same placeholders', () => {
    const holes = (s: string) => (s.match(/\{(;|\d*)\}/g) ?? []).length;
    for (const [from, to] of BACKEND_RULES) {
      expect(to, from).not.toMatch(TURKISH);
      expect(holes(to), from).toBe(holes(from));
    }
  });

  it.each([
    ['Küre', 'Sphere'],
    ['Geometri bulunamadı: abc', 'Geometry not found: abc'],
    ['Onarım denemesi 2–3/6 (tolerans 0.1 mm)', 'Healing attempt 2–3/6 (tolerance 0.1 mm)'],
    ['Yoğun MoM matrisi dolduruluyor (N=1200)', 'Filling the dense MoM matrix (N=1200)'],
    ['Çözücü 2 koduyla sonlandı. Son çıktı: x: y', 'The solver exited with code 2. Last output: x: y'],
    ["Geçersiz istek — mesh.edge: 'Yarıçap' (radius) 0'dan büyük olmalı (girilen: -1); name: Dosya boş", "Invalid request — mesh.edge: 'Radius' (radius) must be greater than 0 (entered: -1); name: The file is empty"],
    ['Ayarlar geçersiz — train.lr: sayı olmalı; data.x: bilinmeyen ayar', 'Invalid settings — train.lr: must be a number; data.x: unknown setting'],
    ["doğrulama (ve last.ckpt) her 200 adımda ≈ 3 dk'da bir", 'validation (and last.ckpt) every 200 steps ≈ every 3 min'],
    ['CPU (4 iş parçacığı)', 'CPU (4 threads)'],
    ['Güven kalibrasyonu için en az 5 doğrulama tasarımı gerekir (bulunan: 3).', 'The confidence calibration needs at least 5 validation designs (found: 3).'],
    ['out of cheese', 'out of cheese'],
  ])('%s', (tr, en) => expect(translateBackend(tr)).toBe(en));

  it('leaves Turkish as it is while the interface is Turkish', () => {
    expect(bt('Küre')).toBe('Küre');
    act(() => useLang.getState().setLang('en'));
    expect(bt('Küre')).toBe('Sphere');
    expect(bt(null)).toBeNull();
  });
});

describe('language', () => {
  it('uses the saved choice, else the browser language, else Turkish', () => {
    expect(detectLang('en', 'tr-TR')).toBe('en');
    expect(detectLang(null, 'tr-TR')).toBe('tr');
    expect(detectLang('de', 'de-DE')).toBe('en');
    expect(detectLang(null, undefined)).toBe('tr');
  });

  it('formats numbers, durations and dates in the current language', () => {
    expect(formatPercent(0.125)).toBe('%12.5');
    expect(formatDuration(75)).toBe('1 dk 15 sn');
    act(() => useLang.getState().setLang('en'));
    expect(formatPercent(0.125)).toBe('12.5%');
    expect(formatDuration(75)).toBe('1 min 15 s');
    expect(formatDateTime('2026-03-05T10:00:00Z')).toContain('Mar');
  });
});

describe('header', () => {
  beforeEach(() => setTransport(createMockTransport()));

  it('shows the brand and switches the language at once, persistently', () => {
    const stop = syncHtmlLang();
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <Routes>
            <Route path="*" element={<Layout />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(screen.getByRole('link', { name: BRAND_TITLE })).toHaveTextContent(BRAND.company);
    expect(screen.getByRole('link', { name: DICTIONARIES.tr.nav.jobs })).toBeInTheDocument();
    expect(document.documentElement.lang).toBe('tr');

    expect(screen.queryByRole('button', { name: 'EN' })).toBeNull(); // the language sits in the preferences menu
    fireEvent.click(screen.getByTestId('prefs'));
    fireEvent.click(screen.getByRole('button', { name: 'EN' }));
    expect(screen.getByRole('link', { name: DICTIONARIES.en.nav.jobs })).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: DICTIONARIES.tr.nav.jobs })).toBeNull();
    expect(screen.getByRole('button', { name: 'EN' })).toHaveAttribute('aria-pressed', 'true');
    expect(document.documentElement.lang).toBe('en');
    expect(window.localStorage.getItem(LANG_KEY)).toBe('en');
    expect(getT()).toBe(DICTIONARIES.en);
    expect(LANGS).toEqual(['tr', 'en']);
    stop();
  });
});
