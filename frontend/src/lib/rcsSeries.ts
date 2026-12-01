import type { Polarization, RcsResponse } from '../api/types';
import { interp1, polPairLabel, toDbsm } from './rcs';

export interface RcsSeries {
  key: string; // e.g. "theta_theta" (rx_tx)
  rx: Polarization;
  tx: Polarization;
  label: string;
  x: number[];
  dbsm: number[];
  sigma: number[];
}

export type AxisKind = 'theta' | 'phi';

/** Chooses which angle is the independent variable of a sweep. */
export function pickAxis(theta: number[], phi: number[]): AxisKind {
  const uniq = (a: number[]) => new Set(a.map((v) => Math.round(v * 1e6))).size;
  if (uniq(theta) <= 1 && uniq(phi) > 1) return 'phi';
  return 'theta';
}

export const COMBOS: { rx: Polarization; tx: Polarization }[] = [
  { rx: 'theta', tx: 'theta' },
  { rx: 'phi', tx: 'phi' },
  { rx: 'theta', tx: 'phi' },
  { rx: 'phi', tx: 'theta' },
];

export function comboKey(rx: Polarization, tx: Polarization): string {
  return `${rx}_${tx}`;
}

export function seriesFromResponse(r: RcsResponse, obsPhiCut?: number): RcsSeries {
  const axis = pickAxis(r.theta_deg, r.phi_deg);
  const xs: number[] = [];
  const db: number[] = [];
  const sg: number[] = [];
  const src = axis === 'phi' ? r.phi_deg : r.theta_deg;
  for (let i = 0; i < src.length; i++) {
    if (obsPhiCut !== undefined && axis === 'theta' && Math.abs(r.phi_deg[i] - obsPhiCut) > 1e-6) continue;
    xs.push(src[i]);
    const s = r.sigma_m2?.[i];
    sg.push(s ?? Math.pow(10, r.sigma_dbsm[i] / 10));
    db.push(r.sigma_dbsm?.[i] ?? toDbsm(s));
  }
  return { key: comboKey(r.rx, r.tx), rx: r.rx, tx: r.tx, label: polPairLabel(r.rx, r.tx), x: xs, dbsm: db, sigma: sg };
}

export function uniqueSorted(a: number[]): number[] {
  return [...new Set(a.map((v) => Math.round(v * 1e6) / 1e6))].sort((p, q) => p - q);
}

/** Value of the series at x (nearest sample). */
export function valueAt(s: { x: number[]; dbsm: number[]; sigma: number[] }, x: number): { dbsm: number; sigma: number } | null {
  if (!s.x.length) return null;
  let best = 0;
  let bd = Infinity;
  for (let i = 0; i < s.x.length; i++) {
    const d = Math.abs(s.x[i] - x);
    if (d < bd) {
      bd = d;
      best = i;
    }
  }
  return { dbsm: s.dbsm[best], sigma: s.sigma[best] };
}

export interface DiffStats {
  diff: number[];
  rms: number;
  maxAbs: number;
}

/** numeric - reference, with the reference interpolated onto the numeric x grid. */
export function diffAgainst(x: number[], dbsm: number[], refX: number[], refDbsm: number[]): DiffStats {
  const diff = x.map((xi, i) => dbsm[i] - interp1(refX, refDbsm, xi));
  const finite = diff.filter((d) => Number.isFinite(d));
  const rms = finite.length ? Math.sqrt(finite.reduce((a, d) => a + d * d, 0) / finite.length) : NaN;
  const maxAbs = finite.length ? Math.max(...finite.map(Math.abs)) : NaN;
  return { diff, rms, maxAbs };
}

export function buildCsv(
  xLabel: string,
  series: RcsSeries[],
  reference?: { label: string; x: number[]; dbsm: number[] } | null,
): string {
  if (!series.length) return '';
  const x = series[0].x;
  const head = [xLabel];
  for (const s of series) head.push(`sigma_dbsm_${s.rx}_${s.tx}`, `sigma_m2_${s.rx}_${s.tx}`);
  if (reference) head.push(reference.label);
  const lines = [head.join(',')];
  for (let i = 0; i < x.length; i++) {
    const row: (number | string)[] = [x[i]];
    for (const s of series) row.push(s.dbsm[i] ?? '', s.sigma[i] ?? '');
    if (reference) row.push(Number(interp1(reference.x, reference.dbsm, x[i]).toFixed(6)));
    lines.push(row.join(','));
  }
  return lines.join('\n') + '\n';
}
