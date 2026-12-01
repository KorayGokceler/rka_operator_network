import type { AngleSpec, JobConfig, Polarization } from '../api/types';

/**
 * Angle sweep helpers. Must match docs/contracts/solver_cli.md:
 *  - a spec is a number, a list of numbers or {start, stop, step} (inclusive stop, FP tolerant)
 *  - incidence set = theta-list x phi-list with theta fastest: i_angle = i_phi * n_theta + i_theta
 *  - excitation = i_angle * n_pol + i_pol
 */

const EPS = 1e-9;

/** Remove binary floating point noise (e.g. 0.30000000000000004 -> 0.3). */
function clean(x: number): number {
  return Math.round(x * 1e9) / 1e9;
}

export function expandAngleSpec(spec: AngleSpec): number[] {
  if (typeof spec === 'number') return [spec];
  if (Array.isArray(spec)) return [...spec];
  const { start, stop, step } = spec;
  if (!Number.isFinite(start) || !Number.isFinite(stop) || !Number.isFinite(step) || step === 0) {
    return [];
  }
  const span = stop - start;
  if (span === 0) return [start];
  if (span * step < 0) return [];
  const n = Math.floor(span / step + EPS * Math.max(1, Math.abs(span / step))) + 1;
  const out: number[] = new Array(n);
  for (let i = 0; i < n; i++) out[i] = clean(start + i * step);
  return out;
}

export function countAngleSpec(spec: AngleSpec): number {
  return expandAngleSpec(spec).length;
}

export interface IncidenceAngle {
  /** i_angle = i_phi * n_theta + i_theta */
  index: number;
  theta_deg: number;
  phi_deg: number;
}

export function incidenceAngles(theta: AngleSpec, phi: AngleSpec): IncidenceAngle[] {
  const th = expandAngleSpec(theta);
  const ph = expandAngleSpec(phi);
  const out: IncidenceAngle[] = [];
  for (let ip = 0; ip < ph.length; ip++) {
    for (let it = 0; it < th.length; it++) {
      out.push({ index: ip * th.length + it, theta_deg: th[it], phi_deg: ph[ip] });
    }
  }
  return out;
}

export interface Excitation {
  index: number;
  i_angle: number;
  i_pol: number;
  theta_deg: number;
  phi_deg: number;
  polarization: Polarization;
}

export function countExcitations(
  excitation: Pick<JobConfig['excitation'], 'theta_deg' | 'phi_deg' | 'polarizations'>,
): number {
  return (
    countAngleSpec(excitation.theta_deg) *
    countAngleSpec(excitation.phi_deg) *
    excitation.polarizations.length
  );
}

export function expandExcitations(
  excitation: Pick<JobConfig['excitation'], 'theta_deg' | 'phi_deg' | 'polarizations'>,
): Excitation[] {
  const angles = incidenceAngles(excitation.theta_deg, excitation.phi_deg);
  const pols = excitation.polarizations;
  const out: Excitation[] = [];
  for (const a of angles) {
    for (let ip = 0; ip < pols.length; ip++) {
      out.push({
        index: a.index * pols.length + ip,
        i_angle: a.index,
        i_pol: ip,
        theta_deg: a.theta_deg,
        phi_deg: a.phi_deg,
        polarization: pols[ip],
      });
    }
  }
  return out;
}

/** Observation directions (bistatic): theta list x phi list, theta fastest. */
export function observationAngles(theta: AngleSpec, phi: AngleSpec): IncidenceAngle[] {
  return incidenceAngles(theta, phi);
}

/** Unit vector r_hat(theta, phi) per docs/CONVENTIONS.md. */
export function rHat(thetaDeg: number, phiDeg: number): [number, number, number] {
  const t = (thetaDeg * Math.PI) / 180;
  const p = (phiDeg * Math.PI) / 180;
  return [Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)];
}

export function thetaHat(thetaDeg: number, phiDeg: number): [number, number, number] {
  const t = (thetaDeg * Math.PI) / 180;
  const p = (phiDeg * Math.PI) / 180;
  return [Math.cos(t) * Math.cos(p), Math.cos(t) * Math.sin(p), -Math.sin(t)];
}

export function phiHat(_thetaDeg: number, phiDeg: number): [number, number, number] {
  const p = (phiDeg * Math.PI) / 180;
  return [-Math.sin(p), Math.cos(p), 0];
}

/** Propagation direction of the incident plane wave: k_i = -r_hat(theta_i, phi_i). */
export function propagationDir(thetaDeg: number, phiDeg: number): [number, number, number] {
  const r = rHat(thetaDeg, phiDeg);
  return [-r[0], -r[1], -r[2]];
}

export function polarizationVector(
  pol: Polarization,
  thetaDeg: number,
  phiDeg: number,
): [number, number, number] {
  return pol === 'theta' ? thetaHat(thetaDeg, phiDeg) : phiHat(thetaDeg, phiDeg);
}

/** Parse "0, 30, 60" or "0 30 60" -> [0,30,60]; returns null if invalid. */
export function parseAngleList(text: string): number[] | null {
  const parts = text
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  if (parts.length === 0) return null;
  const out: number[] = [];
  for (const p of parts) {
    const v = Number(p.replace(',', '.'));
    if (!Number.isFinite(v)) return null;
    out.push(v);
  }
  return out;
}
