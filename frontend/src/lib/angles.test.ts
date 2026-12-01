import { describe, expect, it } from 'vitest';
import {
  countAngleSpec,
  countExcitations,
  expandAngleSpec,
  expandExcitations,
  incidenceAngles,
  parseAngleList,
  polarizationVector,
  propagationDir,
  rHat,
} from './angles';

describe('expandAngleSpec (solver_cli.md semantics)', () => {
  it('number -> single element, list passthrough', () => {
    expect(expandAngleSpec(30)).toEqual([30]);
    expect(expandAngleSpec([0, 10, 45])).toEqual([0, 10, 45]);
  });

  it('inclusive stop', () => {
    expect(expandAngleSpec({ start: 0, stop: 180, step: 1 })).toHaveLength(181);
    expect(expandAngleSpec({ start: 0, stop: 10, step: 5 })).toEqual([0, 5, 10]);
  });

  it('does not overshoot when the step does not divide the span', () => {
    expect(expandAngleSpec({ start: 0, stop: 10, step: 4 })).toEqual([0, 4, 8]);
  });

  it('is tolerant to floating point (0..1 step 0.1 has 11 points)', () => {
    const v = expandAngleSpec({ start: 0, stop: 1, step: 0.1 });
    expect(v).toHaveLength(11);
    expect(v[3]).toBe(0.3);
    expect(v[10]).toBe(1);
    expect(expandAngleSpec({ start: 0, stop: 0.3, step: 0.1 })).toHaveLength(4);
  });

  it('supports descending ranges with negative step and rejects inconsistent ones', () => {
    expect(expandAngleSpec({ start: 10, stop: 0, step: -5 })).toEqual([10, 5, 0]);
    expect(expandAngleSpec({ start: 0, stop: 10, step: -5 })).toEqual([]);
    expect(expandAngleSpec({ start: 0, stop: 10, step: 0 })).toEqual([]);
  });

  it('degenerate range start == stop', () => {
    expect(expandAngleSpec({ start: 45, stop: 45, step: 5 })).toEqual([45]);
    expect(countAngleSpec({ start: 0, stop: 90, step: 30 })).toBe(4);
  });
});

describe('incidence set ordering', () => {
  it('theta varies fastest: i_angle = i_phi * n_theta + i_theta', () => {
    const a = incidenceAngles({ start: 0, stop: 20, step: 10 }, [0, 90]);
    expect(a).toHaveLength(6);
    const nTheta = 3;
    a.forEach((x, i) => expect(x.index).toBe(i));
    expect(a[0]).toMatchObject({ theta_deg: 0, phi_deg: 0 });
    expect(a[2]).toMatchObject({ theta_deg: 20, phi_deg: 0 });
    expect(a[3]).toMatchObject({ theta_deg: 0, phi_deg: 90 });
    // explicit formula
    expect(a[1 * nTheta + 2]).toMatchObject({ theta_deg: 20, phi_deg: 90, index: 5 });
  });

  it('excitation = i_angle * n_pol + i_pol', () => {
    const ex = {
      theta_deg: { start: 0, stop: 20, step: 10 },
      phi_deg: [0, 90] as number[],
      polarizations: ['theta', 'phi'] as ('theta' | 'phi')[],
    };
    const list = expandExcitations(ex);
    expect(list).toHaveLength(12);
    expect(countExcitations(ex)).toBe(12);
    list.forEach((e, i) => expect(e.index).toBe(i));
    expect(list[7]).toMatchObject({ i_angle: 3, i_pol: 1, theta_deg: 0, phi_deg: 90, polarization: 'phi' });
    for (const e of list) expect(e.index).toBe(e.i_angle * 2 + e.i_pol);
  });
});

describe('vectors per CONVENTIONS.md', () => {
  it('r_hat / theta_hat / phi_hat basics', () => {
    expect(rHat(0, 0)).toEqual([0, 0, 1]);
    const r = rHat(90, 90);
    expect(r[0]).toBeCloseTo(0);
    expect(r[1]).toBeCloseTo(1);
    const e = polarizationVector('theta', 0, 0);
    expect(e).toEqual([1, 0, -0]);
    const p = polarizationVector('phi', 0, 90);
    expect(p[0]).toBeCloseTo(-1);
  });

  it('theta_i = 0 travels toward -z', () => {
    const k = propagationDir(0, 0);
    expect(k[2]).toBeCloseTo(-1);
    expect(propagationDir(180, 0)[2]).toBeCloseTo(1);
  });
});

describe('parseAngleList', () => {
  it('parses comma/space separated numbers', () => {
    expect(parseAngleList('0, 30  60;90')).toEqual([0, 30, 60, 90]);
    expect(parseAngleList('1,5')).toEqual([1, 5]);
  });
  it('rejects garbage', () => {
    expect(parseAngleList('a,b')).toBeNull();
    expect(parseAngleList('')).toBeNull();
  });
});
