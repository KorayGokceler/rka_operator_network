/** Analytic-looking RCS / current / convergence models used by the mock backend. */
import type { JobConfig, Polarization } from '../types';
import { mieBistatic } from '../../lib/mie';
import { SPEED_OF_LIGHT, toDbsm } from '../../lib/rcs';
import { expandAngleSpec, rHat } from '../../lib/angles';

export interface GeomInfo {
  shape?: string;
  params: Record<string, unknown>;
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
}

const D2R = Math.PI / 180;

function hash01(a: number, b: number): number {
  const s = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453;
  return s - Math.floor(s);
}

function sinc(x: number): number {
  return Math.abs(x) < 1e-9 ? 1 : Math.sin(x) / x;
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function numeric(v: unknown, d: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : d;
}

export function geomSize(g: GeomInfo): [number, number, number] {
  return [g.bbox_max[0] - g.bbox_min[0], g.bbox_max[1] - g.bbox_min[1], g.bbox_max[2] - g.bbox_min[2]];
}

interface Dir {
  theta: number;
  phi: number;
}

/** RCS in m^2. rx/tx follow CONVENTIONS.md (sigma_{pq}: p receive, q transmit). */
export function modelSigma(
  g: GeomInfo,
  frequencyHz: number,
  inc: Dir,
  obs: Dir,
  rx: Polarization,
  tx: Polarization,
): number {
  const lambda = SPEED_OF_LIGHT / frequencyHz;
  const k = (2 * Math.PI) / lambda;
  const co = rx === tx;
  const noise = (hash01(obs.theta * 0.37 + inc.theta, obs.phi + inc.phi * 3.1) - 0.5) * 0.3; // dB
  const noiseLin = Math.pow(10, noise / 10);

  if (g.shape === 'sphere') {
    const a = numeric(g.params.radius, (g.bbox_max[0] - g.bbox_min[0]) / 2);
    const ri = rHat(inc.theta, inc.phi);
    const ro = rHat(obs.theta, obs.phi);
    const cosScat = Math.max(-1, Math.min(1, ri[0] * ro[0] + ri[1] * ro[1] + ri[2] * ro[2]));
    const thetaEff = Math.acos(cosScat) / D2R; // angle from the backscatter direction
    const m = mieBistatic(a, frequencyHz, thetaEff);
    const psi = (obs.phi - inc.phi) * D2R;
    let s: number;
    if (tx === 'theta') s = rx === 'theta' ? m.sigma_tt * Math.cos(psi) ** 2 : m.sigma_pp * Math.sin(psi) ** 2;
    else s = rx === 'theta' ? m.sigma_tt * Math.sin(psi) ** 2 : m.sigma_pp * Math.cos(psi) ** 2;
    return Math.max(s, 1e-14) * noiseLin;
  }

  if (g.shape === 'plate') {
    const [lx, ly] = [geomSize(g)[0], geomSize(g)[1]];
    const ri = rHat(inc.theta, inc.phi);
    const ro = rHat(obs.theta, obs.phi);
    const X = (k * lx * (ri[0] + ro[0])) / 2;
    const Y = (k * ly * (ri[1] + ro[1])) / 2;
    const amp = (ri[2] + ro[2]) / 2;
    const base = ((4 * Math.PI * lx * lx * ly * ly) / (lambda * lambda)) * amp * amp * sinc(X) ** 2 * sinc(Y) ** 2;
    const edge = 1 + 0.25 * Math.cos(2 * k * lx * Math.sin(inc.theta * D2R) + 1);
    if (co) return Math.max(base * edge, 1e-10) * noiseLin;
    const cross = (lx * ly) / (lambda * lambda) * 0.02 * (1 - Math.abs(amp)) * Math.abs(Math.sin(3 * obs.theta * D2R + 1)) + 1e-9;
    return Math.max(cross * noiseLin, 1e-12);
  }

  // generic body of revolution about z (ogive, almond, cylinder, ...)
  const [sx, sy, sz] = geomSize(g);
  const L = Math.max(sx, sy, sz);
  const D = Math.min(Math.max(sx, sy), Math.max(sz, 1e-3));
  const ri = rHat(inc.theta, inc.phi);
  const ro = rHat(obs.theta, obs.phi);
  const cosScat = ri[0] * ro[0] + ri[1] * ro[1] + ri[2] * ro[2];
  const asp = Math.acos(Math.max(-1, Math.min(1, ri[2]))); // aspect from the z axis
  const broadside = Math.pow(Math.sin(asp), 2);
  const sigma0 = Math.max((Math.PI * (D / 2) * (D / 2)) * 0.8, 1e-3);
  let s =
    sigma0 *
    (0.02 + 1.6 * Math.pow(broadside, 3)) *
    (1 + 0.5 * Math.cos(k * L * Math.cos(asp) * 2 + 0.7)) *
    (0.35 + 0.65 * ((1 + cosScat) / 2) ** 2);
  if (!co) s *= 0.01 * (1 + Math.sin(5 * asp));
  return Math.max(s, 1e-12) * noiseLin;
}

export function modelDbsm(
  g: GeomInfo,
  f: number,
  inc: Dir,
  obs: Dir,
  rx: Polarization,
  tx: Polarization,
): number {
  return toDbsm(modelSigma(g, f, inc, obs, rx, tx));
}

/** Physical-optics-like |J| in A/m on each triangle for a unit plane wave from (theta, phi). */
export function modelCurrents(
  vertices: Float32Array,
  triangles: Uint32Array,
  thetaDeg: number,
  phiDeg: number,
  seed = 1,
): { magnitude: number[]; min: number; max: number } {
  const nt = triangles.length / 3;
  const ri = rHat(thetaDeg, phiDeg);
  const eta0 = 376.730313668;
  const rnd = mulberry32(seed * 7919 + 13);
  const out = new Array<number>(nt);
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < nt; i++) {
    const a = triangles[i * 3] * 3;
    const b = triangles[i * 3 + 1] * 3;
    const c = triangles[i * 3 + 2] * 3;
    const ux = vertices[b] - vertices[a];
    const uy = vertices[b + 1] - vertices[a + 1];
    const uz = vertices[b + 2] - vertices[a + 2];
    const vx = vertices[c] - vertices[a];
    const vy = vertices[c + 1] - vertices[a + 1];
    const vz = vertices[c + 2] - vertices[a + 2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl;
    ny /= nl;
    nz /= nl;
    const cosA = nx * ri[0] + ny * ri[1] + nz * ri[2];
    const lit = Math.abs(cosA); // plates are lit from both sides
    const closedShadow = cosA < 0;
    let m = (2 / eta0) * (closedShadow ? 0.04 : 1) * (0.06 + 0.94 * lit);
    // shadow-boundary / creeping ripple
    m *= 1 + 0.08 * (rnd() - 0.5) + 0.06 * Math.sin(8 * Math.acos(Math.min(1, lit)));
    out[i] = m;
    if (m < min) min = m;
    if (m > max) max = m;
  }
  return { magnitude: out, min, max };
}

/** Number of GMRES iterations used for excitation e (deterministic). */
export function iterationsFor(e: number, nExc: number): number {
  const x = nExc > 1 ? e / (nExc - 1) : 0;
  return Math.round(14 + 9 * Math.sin(x * 9) ** 2 + 4 * hash01(e, 3.7));
}

/** Residual history (relative residual after each iteration). */
export function residualHistory(e: number, nExc: number, tol: number): number[] {
  const n = iterationsFor(e, nExc);
  const rnd = mulberry32(e * 977 + 5);
  const out: number[] = [];
  const rate = Math.log10(tol * 0.6) / n; // per-iteration decade slope (negative)
  for (let i = 1; i <= n; i++) {
    const wiggle = 1 + 0.25 * (rnd() - 0.5) + (i % 7 === 0 ? 0.3 : 0);
    out.push(Math.max(Math.pow(10, rate * i) * wiggle, 1e-12));
  }
  out[n - 1] = Math.min(out[n - 1], tol * 0.8);
  return out;
}

export function pickPhiList(config: JobConfig): number[] {
  return expandAngleSpec(config.excitation.phi_deg);
}
