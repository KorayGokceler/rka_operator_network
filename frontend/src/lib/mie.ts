/**
 * Analytic Mie series for a PEC sphere (Bohren & Huffman conventions).
 * Used by the in-browser mock backend and by unit tests; the real reference
 * comes from GET /api/reference/mie.
 *
 * Incidence from theta_i = 0 (travelling toward -z). Observation angle theta is
 * the usual spherical theta: theta = 0 is backscatter, theta = 180 deg is forward.
 */
import { SPEED_OF_LIGHT } from './rcs';

type C = [number, number];

function cmul(a: C, b: C): C {
  return [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
}
function cdiv(a: C, b: C): C {
  const d = b[0] * b[0] + b[1] * b[1];
  return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
}

interface MieCoeffs {
  a: C[];
  b: C[];
  nmax: number;
}

const cache = new Map<number, MieCoeffs>();

export function mieCoefficients(x: number): MieCoeffs {
  const hit = cache.get(x);
  if (hit) return hit;
  const nmax = Math.max(3, Math.ceil(x + 4 * Math.cbrt(x) + 2));
  const N = nmax + Math.ceil(x) + 30;

  // psi_n by Miller's downward recurrence, normalised against the exact psi_0 / psi_1
  const f = new Float64Array(N + 2);
  f[N + 1] = 0;
  f[N] = 1e-100;
  for (let n = N; n >= 1; n--) f[n - 1] = ((2 * n + 1) / x) * f[n] - f[n + 1];
  const sinx = Math.sin(x);
  const psi1Exact = sinx / x - Math.cos(x);
  const scale = Math.abs(sinx) >= Math.abs(psi1Exact) ? sinx / f[0] : psi1Exact / f[1];
  const psi = new Float64Array(nmax + 1);
  for (let n = 0; n <= nmax; n++) psi[n] = f[n] * scale;

  // chi_n by stable upward recurrence
  const chi = new Float64Array(nmax + 1);
  chi[0] = Math.cos(x);
  chi[1] = Math.cos(x) / x + sinx;
  for (let n = 2; n <= nmax; n++) chi[n] = ((2 * n - 1) / x) * chi[n - 1] - chi[n - 2];

  const a: C[] = [];
  const b: C[] = [];
  for (let n = 1; n <= nmax; n++) {
    const dpsi = psi[n - 1] - (n * psi[n]) / x;
    const dchi = chi[n - 1] - (n * chi[n]) / x;
    // xi = psi - i chi
    const xi: C = [psi[n], -chi[n]];
    const dxi: C = [dpsi, -dchi];
    a.push(cdiv([dpsi, 0], dxi));
    b.push(cdiv([psi[n], 0], xi));
  }
  const res = { a, b, nmax };
  if (cache.size > 64) cache.clear();
  cache.set(x, res);
  return res;
}

export interface MieScattering {
  /** sigma for E parallel to the scattering plane (theta-theta at phi = 0), m^2 */
  sigma_tt: number;
  /** sigma for E perpendicular to the scattering plane (phi-phi at phi = 0), m^2 */
  sigma_pp: number;
}

export function mieBistatic(radius: number, frequencyHz: number, thetaObsDeg: number): MieScattering {
  const k = (2 * Math.PI * frequencyHz) / SPEED_OF_LIGHT;
  const x = k * radius;
  const { a, b, nmax } = mieCoefficients(x);
  const mu = -Math.cos((thetaObsDeg * Math.PI) / 180); // cos of scattering angle from forward
  let s1: C = [0, 0];
  let s2: C = [0, 0];
  let pim1 = 0;
  let pi = 1;
  for (let n = 1; n <= nmax; n++) {
    const tau = n * mu * pi - (n + 1) * pim1;
    const fn = (2 * n + 1) / (n * (n + 1));
    const an = a[n - 1];
    const bn = b[n - 1];
    const t1 = cmul([an[0] * pi + bn[0] * tau, an[1] * pi + bn[1] * tau], [fn, 0]);
    const t2 = cmul([an[0] * tau + bn[0] * pi, an[1] * tau + bn[1] * pi], [fn, 0]);
    s1 = [s1[0] + t1[0], s1[1] + t1[1]];
    s2 = [s2[0] + t2[0], s2[1] + t2[1]];
    const pinext = n === 1 ? 3 * mu * pi : ((2 * n + 1) / n) * mu * pi - ((n + 1) / n) * pim1;
    pim1 = pi;
    pi = pinext;
  }
  const pref = (4 * Math.PI) / (k * k);
  return {
    sigma_tt: pref * (s2[0] * s2[0] + s2[1] * s2[1]),
    sigma_pp: pref * (s1[0] * s1[0] + s1[1] * s1[1]),
  };
}

/** Backscatter (monostatic) RCS of a PEC sphere, m^2. */
export function mieMonostatic(radius: number, frequencyHz: number): number {
  return mieBistatic(radius, frequencyHz, 0).sigma_tt;
}
