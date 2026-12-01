import { describe, expect, it } from 'vitest';
import { finalResidual, isDirectSolver, residualLogRange } from './convergence';
import { defaultJobForm, buildJobConfig } from './jobForm';
import type { Job } from '../api/types';

function jobWith(solverType: string, method: string, setupMethod?: 'mom' | 'mlfma'): Pick<Job, 'config' | 'setup_info'> {
  const cfg = buildJobConfig({ ...defaultJobForm('g1', 1e9), solverType: solverType as never, method: method as never })!;
  return {
    config: cfg as Job['config'],
    setup_info: setupMethod ? { event: 'setup', method: setupMethod, formulation: 'EFIE', memory_bytes: 1 } : null,
  };
}

describe('isDirectSolver', () => {
  it('explicit direct / iterative types', () => {
    expect(isDirectSolver(jobWith('direct', 'mom'))).toBe(true);
    expect(isDirectSolver(jobWith('gmres', 'mom', 'mom'))).toBe(false);
    expect(isDirectSolver(jobWith('bicgstab', 'auto'))).toBe(false);
  });
  it('auto follows the method', () => {
    expect(isDirectSolver(jobWith('auto', 'mom'))).toBe(true);
    expect(isDirectSolver(jobWith('auto', 'auto', 'mom'))).toBe(true);
    expect(isDirectSolver(jobWith('auto', 'auto', 'mlfma'))).toBe(false);
  });
  it('falls back to the data when the method is unknown', () => {
    const j = jobWith('auto', 'auto');
    expect(isDirectSolver(j)).toBe(false);
    expect(isDirectSolver(jobWith('auto', 'mom', 'mom'), [{ iterations: 9, residuals: [1, 0.1, 1e-3] }])).toBe(false);
    expect(isDirectSolver(j, [{ iterations: 1, residuals: [1e-4] }, { iterations: 1, residuals: [2e-4] }])).toBe(true);
    expect(isDirectSolver(j, [{ iterations: 12, residuals: [1, 0.1, 1e-3] }])).toBe(false);
  });
  it('setup event overrides a not-yet-stored setup_info', () => {
    expect(isDirectSolver(jobWith('auto', 'auto'), undefined, { method: 'mom' })).toBe(true);
  });
});

describe('finalResidual', () => {
  it('returns the last residual or null', () => {
    expect(finalResidual({ residuals: [1, 0.5] })).toBe(0.5);
    expect(finalResidual({ residuals: [] })).toBeNull();
  });
});

describe('residualLogRange', () => {
  it('pads a decade around the data', () => {
    expect(residualLogRange([8e-16, 1e-15, 7.5e-16])).toEqual([-17, -14]);
    expect(residualLogRange([1e-3])).toEqual([-4, -2]);
    expect(residualLogRange([])).toBeUndefined();
  });
});
