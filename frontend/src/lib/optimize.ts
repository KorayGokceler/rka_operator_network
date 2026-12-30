/** Pure helpers of the optimisation page. */
import type { DemoFamily, DemoParamSpec } from '../api/demo';
import type { FoundDesign, OptimizeRequest } from '../api/optimize';
import { absoluteParam, clampParams, defaults, formatParam } from './demo';

export interface VariableForm {
  on: boolean;
  lo: number;
  hi: number;
}

export interface OptimizeForm {
  name: string;
  base: Record<string, number>;
  variables: Record<string, VariableForm>;
  frequencies: number[];
  pols: ('theta' | 'phi')[];
  phiFrom: number;
  phiTo: number;
  phiStep: number;
  statistic: OptimizeRequest['statistic'];
  goal: OptimizeRequest['goal'];
  target: number;
  keepVolume: boolean;
  /** percent of the start design's volume */
  volume: number;
  trusted: boolean;
  population: number;
  generations: number;
  /** accepted model − solver difference (dB); null: from the model card */
  limitDb: number | null;
}

export const TRUST_LIMIT = 1.25;

export function initialForm(fam: DemoFamily, base?: Record<string, number>): OptimizeForm {
  const phi = fam.phi_deg.length ? fam.phi_deg : [0, 180];
  const lo = phi[0];
  const hi = phi[phi.length - 1];
  return {
    name: '',
    base: base ? clampParams(fam.params, base) : defaults(fam.params),
    variables: Object.fromEntries(fam.params.map((p) => [p.name, { on: true, lo: p.lo, hi: p.hi }])),
    frequencies: [fam.frequencies_hz[Math.floor((fam.frequencies_hz.length - 1) / 2)]],
    pols: ['theta', 'phi'],
    phiFrom: lo,
    phiTo: hi,
    phiStep: hi - lo > 90 ? 2 : 1,
    statistic: 'mean',
    goal: 'min',
    target: 0,
    keepVolume: true,
    volume: 95,
    trusted: true,
    population: 16,
    generations: 25,
    limitDb: null,
  };
}

export const eliteSize = (population: number) => Math.max(1, Math.floor(population / 3));
/** Designs a search evaluates at most (backend/app/genetic.py: the best third is kept, not computed again). */
export const evaluations = (population: number, generations: number) => population + (generations - 1) * (population - eliteSize(population));

export type FormProblem = 'variables' | 'frequencies' | 'pols' | 'angles' | 'bounds' | 'size';

export function formProblem(f: OptimizeForm, fam: DemoFamily): FormProblem | null {
  const on = fam.params.filter((p) => f.variables[p.name]?.on);
  if (!on.length) return 'variables';
  if (on.some((p) => !(f.variables[p.name].lo < f.variables[p.name].hi) || f.variables[p.name].lo < p.lo - 1e-9 || f.variables[p.name].hi > p.hi + 1e-9)) return 'bounds';
  if (!f.frequencies.length) return 'frequencies';
  if (!f.pols.length) return 'pols';
  const lo = fam.phi_deg[0] ?? 0;
  const hi = fam.phi_deg[fam.phi_deg.length - 1] ?? 180;
  if (!(f.phiFrom <= f.phiTo && f.phiFrom >= lo - 1e-9 && f.phiTo <= hi + 1e-9 && f.phiStep >= 0.1)) return 'angles';
  if (!(f.population >= 4 && f.population <= 400 && f.generations >= 1 && f.generations <= 500 && Number.isInteger(f.population) && Number.isInteger(f.generations))) return 'size';
  return null;
}

export function toRequest(f: OptimizeForm, fam: DemoFamily, model: string): OptimizeRequest {
  return {
    name: f.name.trim(),
    family: fam.id,
    model,
    base: f.base,
    variables: fam.params.filter((p) => f.variables[p.name]?.on).map((p) => ({ name: p.name, lo: f.variables[p.name].lo, hi: f.variables[p.name].hi })),
    frequencies_hz: f.frequencies,
    polarizations: f.pols,
    phi_from: f.phiFrom,
    phi_to: f.phiTo,
    phi_step: f.phiStep,
    statistic: f.statistic,
    goal: f.goal,
    target_dbsm: f.goal === 'target' ? f.target : null,
    min_volume_ratio: f.keepVolume ? f.volume / 100 : null,
    max_coverage: f.trusted ? TRUST_LIMIT : null,
    population: f.population,
    generations: f.generations,
    patience: 8,
    seed: 0,
    limit_db: f.limitDb !== null && f.limitDb > 0 ? f.limitDb : null,
  };
}

/** Value of a parameter as the pages show it: absolute with its unit, or as a change of the base shape. */
export function showParam(fam: DemoFamily, p: DemoParamSpec, value: number): string | null {
  return fam.kind === 'remesh' ? absoluteParam(value, p) : formatParam(value, p.unit);
}

/** Stored value -> number in the input box (metres of the finished model, percent of shares) and back. */
export function inputScale(p: DemoParamSpec): { factor: number; unit: string; digits: number } {
  if (p.unit === 'deg') return { factor: 1, unit: '°', digits: 2 };
  if (p.unit === 'm') return { factor: 1000 * (p.display_scale ?? 1), unit: 'mm', digits: 1 };
  if (p.unit === '-') return { factor: 100, unit: '%', digits: 2 };
  return { factor: p.display_scale ?? 1, unit: '', digits: 3 };
}

/** One curve over the angles: the average (in m^2) over frequencies and polarisations of a design. */
export function meanCurve(curves: number[][][] | null | undefined): number[] | null {
  const rows = curves?.flat() ?? [];
  if (!rows.length) return null;
  return rows[0].map((_, i) => 10 * Math.log10(rows.reduce((s, r) => s + 10 ** (r[i] / 10), 0) / rows.length));
}

/** Parameters and results as CSV (one row per design), for a spreadsheet or a CAD parameter table. */
export function designsCsv(fam: DemoFamily, rows: { label: string; design: FoundDesign; solver?: number | null }[], labels: Record<string, string>): string {
  const esc = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
  const heads = ['design', 'model_dbsm', 'solver_dbsm', 'volume_m3', ...fam.params.map((p) => `${labels[p.name] ?? p.name} [${inputScale(p).unit || '-'}]`)];
  const num = (x: number | null | undefined, d: number) => (x == null || !Number.isFinite(x) ? '' : String(Number(x.toFixed(d))));
  const lines = rows.map(({ label, design, solver }) => [
    esc(label),
    num(design.value_dbsm, 3),
    num(solver, 3),
    design.volume == null ? '' : design.volume.toPrecision(6),
    ...fam.params.map((p) => num(design.params[p.name] * inputScale(p).factor, 4)),
  ]);
  return [heads.map(esc), ...lines].map((l) => l.join(',')).join('\n') + '\n';
}
