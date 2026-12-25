/** Pure helpers of the training page (config flattening, value parsing, curve selection, formatting). */
import type { CurveColumns, Flat, NestedConfig, RunStatus, SchemaEntry } from '../api/training';
import { getT } from '../i18n';

/** Mapping-valued keys edited as one value (as in backend/app/train_config.py DICT_KEYS). */
export const DICT_KEYS = new Set(['train.trainer_kwargs']);

export function flatten(cfg: NestedConfig, prefix = ''): Flat {
  const out: Flat = {};
  for (const [k, v] of Object.entries(cfg ?? {})) {
    const key = `${prefix}${k}`;
    if (v && typeof v === 'object' && !Array.isArray(v) && !DICT_KEYS.has(key)) {
      Object.assign(out, flatten(v as NestedConfig, `${key}.`));
    } else {
      out[key] = v;
    }
  }
  return out;
}

export function unflatten(flat: Flat): NestedConfig {
  const out: NestedConfig = {};
  for (const [k, v] of Object.entries(flat)) {
    const parts = k.split('.');
    let d = out as Record<string, unknown>;
    for (const p of parts.slice(0, -1)) {
      if (!d[p] || typeof d[p] !== 'object' || Array.isArray(d[p])) d[p] = {};
      d = d[p] as Record<string, unknown>;
    }
    d[parts[parts.length - 1]] = v;
  }
  return out;
}

export function sameValue(a: unknown, b: unknown): boolean {
  return stableJson(a) === stableJson(b);
}

function stableJson(v: unknown): string {
  if (v === undefined) return 'undefined';
  if (v && typeof v === 'object' && !Array.isArray(v)) {
    const o = v as Record<string, unknown>;
    return `{${Object.keys(o)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${stableJson(o[k])}`)
      .join(',')}}`;
  }
  if (Array.isArray(v)) return `[${v.map(stableJson).join(',')}]`;
  return JSON.stringify(v);
}

/** Value shown in an input / table cell. */
export function formatValue(v: unknown): string {
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'string') return v;
  if (typeof v === 'number') return String(v);
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  return JSON.stringify(v);
}

/** Text typed into a config field -> value of the schema type (or an error message). Lists / mappings that are
 * not JSON (YAML flow style) are passed on as text; the backend parses them as YAML. */
export function parseInput(entry: Pick<SchemaEntry, 'type' | 'nullable' | 'min' | 'max'>, text: string): {
  value: unknown;
  error: string | null;
} {
  const msg = getT().training.input;
  const t = text.trim();
  if (t === '' || t === 'null') {
    if (entry.nullable || entry.type === 'any') return { value: null, error: null };
    if (entry.type === 'str') return { value: '', error: null };
    return { value: null, error: msg.empty };
  }
  if (entry.type === 'int' || entry.type === 'float') {
    const n = Number(t.replace(',', '.'));
    if (!Number.isFinite(n)) return { value: t, error: msg.number };
    if (entry.type === 'int' && !Number.isInteger(n)) return { value: n, error: msg.integer };
    if (entry.min != null && n < entry.min) return { value: n, error: msg.min(entry.min) };
    if (entry.max != null && n > entry.max) return { value: n, error: msg.max(entry.max) };
    return { value: n, error: null };
  }
  if (entry.type === 'list' || entry.type === 'dict' || entry.type === 'any') {
    try {
      const v = JSON.parse(t);
      if (entry.type === 'list' && !Array.isArray(v)) return { value: v, error: msg.list };
      return { value: v, error: null };
    } catch {
      if (entry.type === 'any') return { value: t, error: null };
      return { value: t, error: null };
    }
  }
  return { value: text, error: null };
}

/* ------------------------------------------------------------------ curves */

/** Loss terms of compute_loss (rka_surrogate.losses) in display order. */
export const LOSS_TERMS = ['sigma', 'F', 'coef', 'sector', 'rank'];
const NOT_COMPONENTS = new Set(['total', 'loss', 'grad_norm']);
/** Validation metrics that are not loss terms (shown in their own chart). */
export const VAL_METRICS = new Set([
  'rms_db',
  'rms_db_all',
  'sector_err_db',
  'spearman',
  'coef_rel',
  'coef_rel_median',
  'coef_rel_rms',
]);

function informative(v: (number | null)[] | undefined): boolean {
  return !!v && v.some((x) => x != null && Number.isFinite(x) && Math.abs(x) > 1e-12);
}

/** Loss components present (and not identically zero) in train or val, known terms first. */
export function lossComponents(train: CurveColumns, val: CurveColumns): string[] {
  const names = new Set<string>();
  for (const [k, v] of Object.entries(train.series))
    if (!NOT_COMPONENTS.has(k) && !VAL_METRICS.has(k) && informative(v)) names.add(k);
  for (const [k, v] of Object.entries(val.series))
    if (!NOT_COMPONENTS.has(k) && !VAL_METRICS.has(k) && !k.startsWith('raw_') && informative(v)) names.add(k);
  const known = LOSS_TERMS.filter((k) => names.has(k));
  return [...known, ...[...names].filter((k) => !LOSS_TERMS.includes(k)).sort()];
}

/** Points of one series without the missing values. */
export function points(steps: number[], ys: (number | null)[] | undefined): { x: number[]; y: number[] } {
  const x: number[] = [];
  const y: number[] = [];
  if (!ys) return { x, y };
  for (let i = 0; i < steps.length; i++) {
    const v = ys[i];
    if (v != null && Number.isFinite(v)) {
      x.push(steps[i]);
      y.push(v);
    }
  }
  return { x, y };
}

/* ------------------------------------------------------------------ formatting */

export function statusClass(s: RunStatus): string {
  switch (s) {
    case 'finished':
      return 'ok';
    case 'failed':
      return 'failed';
    case 'stopped':
    case 'stale':
    case 'unknown':
      return 'cancelled';
    case 'stopping':
      return 'warn';
    default:
      return 'running';
  }
}

export function formatPercent(x: number | null | undefined, digits = 1): string {
  if (x == null || !Number.isFinite(x)) return '—';
  return getT().percent((100 * x).toFixed(digits));
}

export function formatNum(x: number | null | undefined, digits = 4): string {
  if (x == null || !Number.isFinite(x)) return '—';
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return x.toExponential(2);
  return Number(x.toPrecision(digits)).toString();
}

export function formatParams(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return '—';
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} k`;
  return String(n);
}

/** Short duration: "2 sa 05 dk", "4 dk 10 sn", "12 sn". */
export function formatShortDuration(s: number | null | undefined): string {
  if (s == null || !Number.isFinite(s) || s < 0) return '—';
  const u = getT().units;
  const r = Math.round(s);
  const h = Math.floor(r / 3600);
  const m = Math.floor((r % 3600) / 60);
  const sec = r % 60;
  if (h > 0) return `${h} ${u.h} ${String(m).padStart(2, '0')} ${u.min}`;
  if (m > 0) return `${m} ${u.min} ${String(sec).padStart(2, '0')} ${u.s}`;
  return `${sec} ${u.s}`;
}

/** Name of a new run: preset + local time (the backend accepts [A-Za-z0-9._-]). */
export function defaultRunName(preset: string, now = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0');
  return `${preset}-${now.getFullYear()}${p(now.getMonth() + 1)}${p(now.getDate())}-${p(now.getHours())}${p(now.getMinutes())}`;
}

export const RUN_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
