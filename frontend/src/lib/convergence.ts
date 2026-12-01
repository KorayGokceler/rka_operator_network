import type { ConvergenceExcitation, Job, SetupEvent } from '../api/types';

/**
 * True when the job was (or will be) solved with the direct LU solver: no iterative convergence
 * history exists, every excitation reports `iterations: 1` and a single sampled residual.
 */
export function isDirectSolver(
  job: Pick<Job, 'config' | 'setup_info'> | null | undefined,
  excitations?: Pick<ConvergenceExcitation, 'iterations' | 'residuals'>[],
  setup?: Pick<SetupEvent, 'method'> | null,
): boolean {
  if (job) {
    const type = job.config.solver.type;
    if (type === 'direct') return true;
    if (type !== 'auto') return false;
  }
  // solver "auto": the recorded data decides when there is any (an iterative history proves GMRES) ...
  if (excitations && excitations.length > 0) {
    return excitations.every((e) => e.iterations <= 1 && e.residuals.length <= 1);
  }
  // ... otherwise the method does (auto: MoM -> direct LU, MLFMA -> GMRES)
  const method = setup?.method ?? job?.setup_info?.method ?? (job?.config.method === 'auto' ? null : job?.config.method);
  return method === 'mom';
}

/** Last residual of an excitation (direct solver: the single sampled value), or null. */
export function finalResidual(e: Pick<ConvergenceExcitation, 'residuals'>): number | null {
  const r = e.residuals;
  return r.length ? r[r.length - 1] : null;
}

/** log10 y-axis range padded by a decade on both sides, so a cluster of near-equal residuals stays readable. */
export function residualLogRange(values: number[]): [number, number] | undefined {
  const v = values.filter((x) => Number.isFinite(x) && x > 0);
  if (!v.length) return undefined;
  const lo = Math.floor(Math.log10(Math.min(...v)));
  const hi = Math.ceil(Math.log10(Math.max(...v)));
  return [lo - 1, hi + 1];
}
