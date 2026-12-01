import { describe, expect, it } from 'vitest';
import { DBSM_FLOOR, fromDbsm, interp1, polPairLabel, toDbsm, wavelength } from './rcs';
import { mieMonostatic, mieBistatic } from './mie';

describe('dBsm conversion', () => {
  it('10 log10(sigma)', () => {
    expect(toDbsm(1)).toBeCloseTo(0);
    expect(toDbsm(10)).toBeCloseTo(10);
    expect(toDbsm(0.01)).toBeCloseTo(-20);
    expect(toDbsm(Math.PI)).toBeCloseTo(4.9715, 3);
  });
  it('floors at -400 dBsm for sigma = 0 or invalid', () => {
    expect(toDbsm(0)).toBe(DBSM_FLOOR);
    expect(toDbsm(-1)).toBe(DBSM_FLOOR);
    expect(toDbsm(NaN)).toBe(DBSM_FLOOR);
    expect(toDbsm(1e-60)).toBe(DBSM_FLOOR);
  });
  it('round trip', () => {
    expect(fromDbsm(toDbsm(2.5))).toBeCloseTo(2.5);
  });
});

describe('helpers', () => {
  it('wavelength at 300 MHz ~ 1 m', () => {
    expect(wavelength(3e8)).toBeCloseTo(0.99931, 4);
  });
  it('interp1 clamps and interpolates', () => {
    expect(interp1([0, 10], [0, 100], 5)).toBe(50);
    expect(interp1([0, 10], [0, 100], -3)).toBe(0);
    expect(interp1([0, 10], [0, 100], 99)).toBe(100);
  });
  it('pol labels: p = receive, q = transmit', () => {
    expect(polPairLabel('theta', 'phi')).toBe('θφ');
  });
});

describe('Mie PEC sphere (mock reference)', () => {
  const c = 299792458;
  const f = (ka: number, a = 1) => (ka * c) / (2 * Math.PI * a);
  it('Rayleigh regime: sigma/(pi a^2) ~ 9 (ka)^4', () => {
    const ka = 0.1;
    const ratio = mieMonostatic(1, f(ka)) / Math.PI;
    expect(ratio / (9 * ka ** 4)).toBeGreaterThan(0.9);
    expect(ratio / (9 * ka ** 4)).toBeLessThan(1.1);
  });
  it('optical regime: sigma -> pi a^2 (within resonance ripple)', () => {
    const ratio = mieMonostatic(1, f(30)) / Math.PI;
    expect(ratio).toBeGreaterThan(0.6);
    expect(ratio).toBeLessThan(1.5);
  });
  it('first resonance peak around ka ~ 1', () => {
    const ratio = mieMonostatic(1, f(1.0)) / Math.PI;
    expect(ratio).toBeGreaterThan(3);
    expect(ratio).toBeLessThan(4.5);
  });
  it('bistatic at theta = 0 equals the monostatic value and E/H planes agree there', () => {
    const b = mieBistatic(1, f(5), 0);
    expect(b.sigma_tt).toBeCloseTo(mieMonostatic(1, f(5)), 8);
    expect(b.sigma_pp).toBeCloseTo(b.sigma_tt, 6);
  });
  it('forward scattering peak is large', () => {
    const b = mieBistatic(1, f(6), 180);
    expect(b.sigma_tt).toBeGreaterThan(mieMonostatic(1, f(6)) * 5);
  });
});
