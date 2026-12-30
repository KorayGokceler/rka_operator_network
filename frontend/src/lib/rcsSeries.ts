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
  /** positions in ``x`` whose excitation did not converge (absent: all converged) */
  bad?: number[];
}

export type AxisKind = 'theta' | 'phi';

/** How an angle set (theta list x phi list) is swept. */
export type SweepKind = 'point' | 'theta' | 'phi' | 'grid';

function uniq(a: ArrayLike<number>): number[] {
  const seen = new Map<number, number>();
  for (let i = 0; i < a.length; i++) {
    const k = Math.round(a[i] * 1e6);
    if (!seen.has(k)) seen.set(k, a[i]);
  }
  return [...seen.values()];
}

/** Classifies the angle data: a single value in both, a θ sweep, a φ sweep, or a θ×φ grid. */
export function sweepKind(theta: ArrayLike<number>, phi: ArrayLike<number>): SweepKind {
  const nt = uniq(theta).length;
  const np = uniq(phi).length;
  if (nt > 1 && np > 1) return 'grid';
  if (np > 1) return 'phi';
  if (nt > 1) return 'theta';
  return 'point';
}

/** Chooses which angle is the independent variable of a sweep (φ only if θ is constant and φ varies). */
export function pickAxis(theta: number[], phi: number[]): AxisKind {
  return sweepKind(theta, phi) === 'phi' ? 'phi' : 'theta';
}

/**
 * Axis actually plotted for a given angle set: a pure sweep decides by itself, for a 2-D grid the user's
 * choice (default θ, i.e. one curve per φ-cut) is used.
 */
export function effectiveAxis(kind: SweepKind, preferred: AxisKind): AxisKind {
  if (kind === 'phi') return 'phi';
  if (kind === 'grid') return preferred;
  return 'theta';
}

/**
 * Query parameters selecting the monostatic cut to fetch (docs/contracts/rest_api.md): a φ-cut for the θ axis,
 * a θ-cut for the φ axis. For pure sweeps the single fixed angle is passed explicitly.
 */
export function monostaticCutQuery(
  axis: AxisKind,
  thetas: number[],
  phis: number[],
  thetaCut?: number,
  phiCut?: number,
): { excitation_phi_deg?: number; excitation_theta_deg?: number } {
  if (axis === 'phi') {
    const t = thetaCut ?? thetas[0];
    return t === undefined ? {} : { excitation_theta_deg: t };
  }
  const p = phiCut ?? phis[0];
  return p === undefined ? {} : { excitation_phi_deg: p };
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

export interface SeriesCut {
  /** keep only samples at this φ (θ axis of a grid) */
  phi?: number;
  /** keep only samples at this θ (φ axis of a grid) */
  theta?: number;
  /** force the independent variable; default: derived from the (cut) data */
  axis?: AxisKind;
}

export function seriesFromResponse(r: RcsResponse, cut: SeriesCut = {}): RcsSeries {
  const keep: number[] = [];
  for (let i = 0; i < r.theta_deg.length; i++) {
    if (cut.phi !== undefined && Math.abs(r.phi_deg[i] - cut.phi) > 1e-6) continue;
    if (cut.theta !== undefined && Math.abs(r.theta_deg[i] - cut.theta) > 1e-6) continue;
    keep.push(i);
  }
  const th = keep.map((i) => r.theta_deg[i]);
  const ph = keep.map((i) => r.phi_deg[i]);
  const axis = cut.axis ?? pickAxis(th, ph);
  const src = axis === 'phi' ? ph : th;
  const xs: number[] = [];
  const db: number[] = [];
  const sg: number[] = [];
  keep.forEach((i, k) => {
    xs.push(src[k]);
    const s = r.sigma_m2?.[i];
    sg.push(s ?? Math.pow(10, r.sigma_dbsm[i] / 10));
    db.push(r.sigma_dbsm?.[i] ?? toDbsm(s));
  });
  const out: RcsSeries = { key: comboKey(r.rx, r.tx), rx: r.rx, tx: r.tx, label: polPairLabel(r.rx, r.tx), x: xs, dbsm: db, sigma: sg };
  if (r.unconverged?.length) {
    const set = new Set(r.unconverged);
    const bad = keep.flatMap((i, k) => (set.has(i) ? [k] : []));
    if (bad.length) out.bad = bad;
  }
  return out;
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
  // only when there is something to say: 1 marks a sample whose excitation did not converge
  const flagged = series.filter((s) => s.bad?.length);
  for (const s of flagged) head.push(`not_converged_${s.rx}_${s.tx}`);
  if (reference) head.push(reference.label);
  const lines = [head.join(',')];
  for (let i = 0; i < x.length; i++) {
    const row: (number | string)[] = [x[i]];
    for (const s of series) row.push(s.dbsm[i] ?? '', s.sigma[i] ?? '');
    for (const s of flagged) row.push(s.bad!.includes(i) ? 1 : 0);
    if (reference) row.push(Number(interp1(reference.x, reference.dbsm, x[i]).toFixed(6)));
    lines.push(row.join(','));
  }
  return lines.join('\n') + '\n';
}

/** Grid for the 3-D lobe: db[ip][it] over theta[it], phi[ip]. */
export interface PatternGrid {
  theta: number[];
  phi: number[];
  db: number[][];
}

/**
 * Builds the 3-D pattern grid from monostatic responses. Either one response per φ-cut (each covering the same
 * θ list), or a single response of a φ sweep at constant θ (which becomes a one-θ ring).
 */
export function patternGridFromResponses(rs: { theta_deg: number[]; phi_deg: number[]; sigma_dbsm: number[] }[]): PatternGrid | null {
  if (!rs.length) return null;
  if (rs.length === 1 && pickAxis(rs[0].theta_deg, rs[0].phi_deg) === 'phi') {
    const r = rs[0];
    return { theta: [r.theta_deg[0]], phi: [...r.phi_deg], db: r.sigma_dbsm.map((v) => [v]) };
  }
  return { theta: rs[0].theta_deg, phi: rs.map((r) => r.phi_deg[0]), db: rs.map((r) => r.sigma_dbsm) };
}
