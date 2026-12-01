/** RCS helpers. dBsm = 10 log10(sigma / 1 m^2), floored at -400 dBsm (sigma = 0). */
export const DBSM_FLOOR = -400;

export function toDbsm(sigmaM2: number): number {
  if (!(sigmaM2 > 0)) return DBSM_FLOOR;
  return Math.max(DBSM_FLOOR, 10 * Math.log10(sigmaM2));
}

export function fromDbsm(db: number): number {
  return Math.pow(10, db / 10);
}

export function sigmaToDbsmArray(sigma: ArrayLike<number>): number[] {
  const out = new Array<number>(sigma.length);
  for (let i = 0; i < sigma.length; i++) out[i] = toDbsm(sigma[i]);
  return out;
}

export const SPEED_OF_LIGHT = 299792458;

export function wavelength(frequencyHz: number): number {
  return SPEED_OF_LIGHT / frequencyHz;
}

/** Linear interpolation of (xs, ys) at x, xs ascending. Clamps outside. */
export function interp1(xs: ArrayLike<number>, ys: ArrayLike<number>, x: number): number {
  const n = xs.length;
  if (n === 0) return NaN;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const t = (x - xs[lo]) / (xs[hi] - xs[lo] || 1);
  return ys[lo] + t * (ys[hi] - ys[lo]);
}

export const POL_SYMBOL = { theta: 'θ', phi: 'φ' } as const;

/** sigma_{pq}: p = receive, q = transmit (docs/CONVENTIONS.md). Label "θφ" = rx θ, tx φ. */
export function polPairLabel(rx: 'theta' | 'phi', tx: 'theta' | 'phi'): string {
  return `${POL_SYMBOL[rx]}${POL_SYMBOL[tx]}`;
}
