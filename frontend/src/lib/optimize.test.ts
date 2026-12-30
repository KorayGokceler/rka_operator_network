import { describe, expect, it } from 'vitest';
import type { DemoFamily } from '../api/demo';
import { designsCsv, evaluations, formProblem, initialForm, meanCurve, toRequest } from './optimize';

const fam = {
  id: 'f', kind: 'remesh',
  params: [
    { name: 'span', lo: 1, hi: 2, default: 1.5, unit: 'm', description: '', display_scale: 2 },
    { name: 'camber', lo: 0, hi: 0.1, default: 0.02, unit: '-', description: '' },
  ],
  frequencies_hz: [1e9, 2e9], phi_deg: [0, 90, 180], theta_deg: [90],
} as unknown as DemoFamily;

describe('optimisation form', () => {
  it('starts with a request the server accepts and keeps the handed design as the start', () => {
    const f = initialForm(fam, { span: 1.8, camber: 5 });
    expect(formProblem(f, fam)).toBeNull();
    const r = toRequest(f, fam, '/m');
    expect(r.base).toEqual({ span: 1.8, camber: 0.1 }); // clamped to the training range
    expect(r.variables).toHaveLength(2);
    expect(r).toMatchObject({ frequencies_hz: [1e9], min_volume_ratio: 0.95, max_coverage: 1.25, target_dbsm: null });
  });

  it('names what is wrong', () => {
    const f = initialForm(fam);
    expect(formProblem({ ...f, variables: {} }, fam)).toBe('variables');
    expect(formProblem({ ...f, variables: { span: { on: true, lo: 0.5, hi: 2 } } }, fam)).toBe('bounds');
    expect(formProblem({ ...f, frequencies: [] }, fam)).toBe('frequencies');
    expect(formProblem({ ...f, pols: [] }, fam)).toBe('pols');
    expect(formProblem({ ...f, phiTo: 200 }, fam)).toBe('angles');
    expect(formProblem({ ...f, population: 2 }, fam)).toBe('size');
  });

  it('counts evaluations like the server (best third kept)', () => {
    expect(evaluations(16, 25)).toBe(16 + 24 * 11);
    expect(evaluations(6, 3)).toBe(14);
  });
});

describe('results', () => {
  it('averages curves in square metres', () => {
    expect(meanCurve([[[0, 10]], [[0, 10]]])).toEqual([0, 10]);
    expect(meanCurve([[[0]], [[10]]])![0]).toBeCloseTo(10 * Math.log10(5.5));
    expect(meanCurve(null)).toBeNull();
  });

  it('exports values in the units the page shows', () => {
    const d = { n: 1, generation: 0, params: { span: 1.5, camber: 0.02 }, value_dbsm: -20, score: 0, volume: 0.5, coverage: 1 };
    const lines = designsCsv(fam, [{ label: 'A, 1', design: d, solver: null }], { span: 'Kanat' }).trim().split('\n');
    expect(lines[0]).toBe('design,model_dbsm,solver_dbsm,volume_m3,Kanat [mm],camber [%]');
    expect(lines[1]).toBe('"A, 1",-20,,0.500000,3000,2');
  });
});
