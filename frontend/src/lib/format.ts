import { getLocale, getT, useLang } from '../i18n';

export type FreqUnit = 'Hz' | 'kHz' | 'MHz' | 'GHz';

export const FREQ_UNIT_FACTOR: Record<FreqUnit, number> = {
  Hz: 1,
  kHz: 1e3,
  MHz: 1e6,
  GHz: 1e9,
};

export function toHz(value: number, unit: FreqUnit): number {
  return value * FREQ_UNIT_FACTOR[unit];
}

export function fromHz(hz: number, unit: FreqUnit): number {
  return hz / FREQ_UNIT_FACTOR[unit];
}

export function bestFreqUnit(hz: number): FreqUnit {
  const a = Math.abs(hz);
  if (a >= 1e9) return 'GHz';
  if (a >= 1e6) return 'MHz';
  if (a >= 1e3) return 'kHz';
  return 'Hz';
}

function trimNumber(x: number, digits: number): string {
  return Number(x.toFixed(digits)).toString();
}

export function formatFrequency(hz: number): string {
  const u = bestFreqUnit(hz);
  return `${trimNumber(fromHz(hz, u), 4)} ${u}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let v = bytes;
  let i = 0;
  while (Math.abs(v) >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(v >= 10 ? 1 : 2)} ${units[i]}`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '—';
  const u = getT().units;
  if (seconds < 1) return `${(seconds * 1000).toFixed(0)} ${u.ms}`;
  if (seconds < 60) return `${seconds.toFixed(1)} ${u.s}`;
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h} ${u.h} ${m} ${u.min} ${r} ${u.s}`;
  return `${m} ${u.min} ${r} ${u.s}`;
}

export function formatInt(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return '—';
  const sign = n < 0 ? '-' : '';
  // narrow no-break space as thousands separator: unambiguous next to decimal points
  return sign + Math.round(Math.abs(n)).toString().replace(/\B(?=(\d{3})+(?!\d))/g, '\u202f');
}

export function formatNumber(x: number | null | undefined, digits = 3): string {
  if (x == null || !Number.isFinite(x)) return '—';
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return x.toExponential(digits - 1);
  return Number(x.toPrecision(digits)).toString();
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleString(getLocale(), { dateStyle: useLang.getState().lang === 'tr' ? 'short' : 'medium', timeStyle: 'medium' });
}

export function formatLength(m: number): string {
  const a = Math.abs(m);
  if (a >= 1) return `${trimNumber(m, 3)} m`;
  if (a >= 1e-2) return `${trimNumber(m * 100, 2)} cm`;
  return `${trimNumber(m * 1000, 2)} mm`;
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
