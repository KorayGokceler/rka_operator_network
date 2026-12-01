import { describe, expect, it } from 'vitest';
import { angleForm, angleFormToSpec, buildJobConfig, defaultJobForm, hasErrors, validateJobForm } from './jobForm';

describe('angle form -> spec', () => {
  it('single / range / list', () => {
    expect(angleFormToSpec(angleForm({ mode: 'single', single: 30 }))).toBe(30);
    expect(angleFormToSpec(angleForm({ mode: 'range', start: 0, stop: 90, step: 5 }))).toEqual({ start: 0, stop: 90, step: 5 });
    expect(angleFormToSpec(angleForm({ mode: 'list', list: '0, 45' }))).toEqual([0, 45]);
  });
  it('invalid ranges give null', () => {
    expect(angleFormToSpec(angleForm({ mode: 'range', start: 0, stop: 90, step: 0 }))).toBeNull();
    expect(angleFormToSpec(angleForm({ mode: 'range', start: 0, stop: 90, step: -1 }))).toBeNull();
    expect(angleFormToSpec(angleForm({ mode: 'list', list: 'x' }))).toBeNull();
  });
  it('degenerate range collapses to a number', () => {
    expect(angleFormToSpec(angleForm({ mode: 'range', start: 10, stop: 10, step: 1 }))).toBe(10);
  });
});

describe('buildJobConfig / validation', () => {
  it('builds the solver_cli.md structure', () => {
    const f = { ...defaultJobForm('g_1', 1e9), mode: 'bistatic' as const };
    const cfg = buildJobConfig(f)!;
    expect(cfg.frequency_hz).toBe(1e9);
    expect(cfg.formulation).toEqual({ type: 'auto', alpha: 0.5 });
    expect(cfg.excitation.mode).toBe('bistatic');
    expect(cfg.excitation.polarizations).toEqual(['theta', 'phi']);
    expect(cfg.observation).toBeDefined();
    expect(cfg.outputs).toEqual({ save_currents: 'first', save_coefficients: false });
  });
  it('monostatic config has no observation block', () => {
    expect(buildJobConfig(defaultJobForm('g_1'))!.observation).toBeUndefined();
  });
  it('validation catches common problems', () => {
    const base = defaultJobForm('g_1');
    expect(hasErrors(validateJobForm(base))).toBe(false);
    expect(validateJobForm({ ...base, geometryId: null }).geometry).toBe(true);
    expect(validateJobForm({ ...base, frequencyHz: 0 }).frequency).toBe(true);
    expect(validateJobForm({ ...base, polTheta: false, polPhi: false }).pols).toBe(true);
    expect(validateJobForm({ ...base, tol: 0 }).tol).toBe(true);
    expect(validateJobForm({ ...base, solverType: 'direct', method: 'mlfma' }).directMlfma).toBe(true);
    expect(validateJobForm({ ...base, theta: angleForm({ mode: 'range', start: 0, stop: 180, step: 0.001 }) }).tooMany).toBe(true);
  });
});
