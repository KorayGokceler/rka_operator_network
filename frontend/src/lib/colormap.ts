export type ColormapName = 'inferno' | 'viridis' | 'jet';
/** Selectable colour maps; the first two are perceptually uniform (equal steps look equal, also in grey). */
export const COLORMAPS: readonly ColormapName[] = ['inferno', 'viridis', 'jet'];

type RGB = [number, number, number];

/** matplotlib viridis sampled at 0, 0.1, ..., 1.0 */
const VIRIDIS: RGB[] = [
  [0.267004, 0.004874, 0.329415],
  [0.282327, 0.140926, 0.457517],
  [0.253935, 0.265254, 0.529983],
  [0.206756, 0.371758, 0.553117],
  [0.163625, 0.471133, 0.558148],
  [0.127568, 0.566949, 0.550556],
  [0.134692, 0.658636, 0.517649],
  [0.266941, 0.748751, 0.440573],
  [0.477504, 0.821444, 0.318195],
  [0.741388, 0.873449, 0.149561],
  [0.993248, 0.906157, 0.143936],
];

/** matplotlib inferno, 12 equal steps from 0.08 to 0.95: the black and white ends would vanish into the ground */
const INFERNO: RGB[] = [
  [0.0613, 0.0366, 0.1776],
  [0.1834, 0.0403, 0.355],
  [0.3163, 0.0535, 0.4251],
  [0.4474, 0.1016, 0.4311],
  [0.5721, 0.1458, 0.4064],
  [0.6946, 0.195, 0.3544],
  [0.8071, 0.2627, 0.2789],
  [0.902, 0.3645, 0.1841],
  [0.9613, 0.4887, 0.0843],
  [0.987, 0.6305, 0.0309],
  [0.9775, 0.7823, 0.1859],
  [0.9464, 0.9372, 0.4586],
];

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function lerpStops(stops: RGB[], t: number): RGB {
  const x = clamp01(t) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** Classic "jet" (MATLAB/matplotlib piecewise-linear definition). */
function jet(t: number): RGB {
  const x = clamp01(t);
  const r = clamp01(1.5 - Math.abs(4 * x - 3));
  const g = clamp01(1.5 - Math.abs(4 * x - 2));
  const b = clamp01(1.5 - Math.abs(4 * x - 1));
  return [r, g, b];
}

/** Colormap lookup: t in [0,1] -> [r,g,b] in [0,1]. NaN maps to 0. */
export function colormapRGB(name: ColormapName, t: number): RGB {
  if (!(t === t)) t = 0;
  return name === 'jet' ? jet(t) : lerpStops(name === 'viridis' ? VIRIDIS : INFERNO, t);
}

export function colormapCss(name: ColormapName, t: number): string {
  const [r, g, b] = colormapRGB(name, t);
  return `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
}

export function colormapGradientCss(name: ColormapName, direction = 'to top', n = 24): string {
  const stops: string[] = [];
  for (let i = 0; i < n; i++) stops.push(`${colormapCss(name, i / (n - 1))} ${((i / (n - 1)) * 100).toFixed(1)}%`);
  return `linear-gradient(${direction}, ${stops.join(', ')})`;
}

export type ScaleMode = 'linear' | 'db';

export interface ColorScale {
  /** value shown at the bottom of the colorbar */
  lo: number;
  /** value shown at the top */
  hi: number;
  unit: string;
}

/**
 * Map magnitudes to normalized [0,1] values.
 * linear: (v - min) / (max - min)
 * db:     20 log10(v / max), clamped to [-range, 0]  ->  (db + range) / range
 */
export function normalizeValues(
  values: ArrayLike<number>,
  mode: ScaleMode,
  min: number,
  max: number,
  dynamicRangeDb = 40,
): { norm: Float32Array; scale: ColorScale } {
  const n = values.length;
  const norm = new Float32Array(n);
  if (mode === 'linear') {
    const span = max - min || 1;
    for (let i = 0; i < n; i++) norm[i] = clamp01((values[i] - min) / span);
    return { norm, scale: { lo: min, hi: max, unit: '' } };
  }
  const ref = max > 0 ? max : 1;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    const db = v > 0 ? 20 * Math.log10(v / ref) : -dynamicRangeDb;
    norm[i] = clamp01((db + dynamicRangeDb) / dynamicRangeDb);
  }
  return { norm, scale: { lo: -dynamicRangeDb, hi: 0, unit: 'dB' } };
}

/** Per-element RGB (normalized unsigned bytes) for a normalized value array. */
export function colorizeToBytes(norm: ArrayLike<number>, name: ColormapName): Uint8Array {
  const n = norm.length;
  // LUT for speed on large meshes
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = colormapRGB(name, i / 255);
    lut[i * 3] = Math.round(r * 255);
    lut[i * 3 + 1] = Math.round(g * 255);
    lut[i * 3 + 2] = Math.round(b * 255);
  }
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const k = Math.round(clamp01(norm[i]) * 255) * 3;
    out[i * 3] = lut[k];
    out[i * 3 + 1] = lut[k + 1];
    out[i * 3 + 2] = lut[k + 2];
  }
  return out;
}
