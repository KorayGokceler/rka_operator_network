/** Pure helpers of the live demo page (formatting, interpolation, incidence geometry). */

export interface ParamLike {
  name: string;
  lo: number;
  hi: number;
  default: number;
  unit: string;
}

/** "+5.2°" for angles, "+8.0 %" for relative changes ("-" unit). */
export function formatParam(value: number, unit: string): string {
  const sign = value > 0 ? '+' : value < 0 ? '−' : '±';
  const a = Math.abs(value);
  if (unit === 'deg') return `${sign}${a.toFixed(1)}°`;
  if (unit === '-' || unit === '') return `${sign}${(a * 100).toFixed(1)} %`;
  return `${sign}${a.toPrecision(3)} ${unit}`;
}

export function sliderStep(p: ParamLike): number {
  const span = p.hi - p.lo;
  return span > 0 ? Number((span / 200).toPrecision(2)) : 1;
}

export function defaults(params: ParamLike[]): Record<string, number> {
  return Object.fromEntries(params.map((p) => [p.name, p.default]));
}

/** Uniform random design inside the box (rng in [0, 1)). */
export function randomParams(params: ParamLike[], rng: () => number = Math.random): Record<string, number> {
  return Object.fromEntries(params.map((p) => [p.name, Number((p.lo + (p.hi - p.lo) * rng()).toPrecision(4))]));
}

export function clampParams(params: ParamLike[], values: Record<string, number>): Record<string, number> {
  return Object.fromEntries(
    params.map((p) => {
      const v = values[p.name];
      return [p.name, Number.isFinite(v) ? Math.min(p.hi, Math.max(p.lo, v)) : p.default];
    }),
  );
}

/** Linear interpolation of y(x) at x0 (x ascending); null values break the curve. */
/**
 * Frequency of a validation example closest in spirit to the current choice: the design's frequency at the grid index
 * nearest to `current` (designs may store jittered frequencies), else the design frequency nearest to `current`.
 */
export function valFrequency(designFreqs: number[], grid: number[], current: number): number {
  const nearest = (xs: number[]) => xs.reduce((bi, x, i) => (Math.abs(x - current) < Math.abs(xs[bi] - current) ? i : bi), 0);
  if (!designFreqs.length) return current;
  if (grid.length === designFreqs.length && grid.length > 0) return designFreqs[nearest(grid)];
  return designFreqs[nearest(designFreqs)];
}

/** Frequency options of the select: the family grid plus the current value when it is not on the grid. */
export function frequencyOptions(grid: number[], current: number): number[] {
  return grid.some((f) => f === current) ? grid : [...grid, current].sort((a, b) => a - b);
}

export function interpAt(x: number[], y: (number | null)[], x0: number): number | null {
  if (!x.length) return null;
  if (x0 <= x[0]) return y[0];
  if (x0 >= x[x.length - 1]) return y[x.length - 1];
  let i = 1;
  while (i < x.length && x[i] < x0) i++;
  const a = y[i - 1];
  const b = y[i];
  if (a == null || b == null) return a ?? b;
  const f = (x0 - x[i - 1]) / (x[i] - x[i - 1] || 1);
  return a + (b - a) * f;
}

export type Vec3 = [number, number, number];

/** Unit vector toward the source (monostatic: the radar) at (θ, φ) in degrees. */
export function directionTo(thetaDeg: number, phiDeg: number): Vec3 {
  const t = (thetaDeg * Math.PI) / 180;
  const p = (phiDeg * Math.PI) / 180;
  return [Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)];
}

/** Unit polarisation vector of the incident E field: θ̂ or φ̂ at (θ, φ). */
export function polarizationVector(thetaDeg: number, phiDeg: number, pol: 'theta' | 'phi'): Vec3 {
  const t = (thetaDeg * Math.PI) / 180;
  const p = (phiDeg * Math.PI) / 180;
  return pol === 'theta'
    ? [Math.cos(t) * Math.cos(p), Math.cos(t) * Math.sin(p), -Math.sin(t)]
    : [-Math.sin(p), Math.cos(p), 0];
}

/** Writes triangle-soup positions (9 floats per triangle) of `vertices` into `out` (in place). */
export function fillSoupPositions(out: Float32Array, vertices: ArrayLike<number>, triangles: ArrayLike<number>): void {
  const nt = triangles.length / 3;
  for (let i = 0; i < nt; i++) {
    for (let c = 0; c < 3; c++) {
      const vi = triangles[i * 3 + c] * 3;
      const o = i * 9 + c * 3;
      out[o] = vertices[vi];
      out[o + 1] = vertices[vi + 1];
      out[o + 2] = vertices[vi + 2];
    }
  }
}

export function maxOf(a: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
  return m;
}

export type ConfidenceLevel = 'high' | 'medium' | 'low' | 'outside';

/** Confidence score at a tolerance; the thresholds are those of surrogate/rka_surrogate/confidence.py. */
export function confidenceAt(c: { prob_within: [number, number][]; outside: string[] }, tolDb: number): { score: number; level: ConfidenceLevel } | null {
  const hit = c.prob_within.find(([t]) => t === tolDb);
  if (!hit) return null;
  const score = hit[1];
  return { score, level: c.outside.length ? 'outside' : score >= 0.8 ? 'high' : score >= 0.5 ? 'medium' : 'low' };
}

/** Closed outline (upper edge forward, lower edge back) of the error bars around a curve, clamped to the plotted range. */
export function bandOutline(x: number[], y: (number | null)[], half: (number | null)[], lo: number, hi: number): { x: number[]; y: number[] } | null {
  if (x.length !== half.length || x.length !== y.length) return null;
  const clamp = (v: number) => Math.min(hi, Math.max(lo, v));
  const pts = x.flatMap((xi, i) => {
    const c = y[i];
    const h = half[i];
    return c == null || h == null ? [] : [{ xi, up: clamp(c + h), dn: clamp(c - h) }];
  });
  if (pts.length < 2) return null;
  const back = [...pts].reverse();
  return { x: [...pts, ...back].map((p) => p.xi), y: [...pts.map((p) => p.up), ...back.map((p) => p.dn)] };
}
