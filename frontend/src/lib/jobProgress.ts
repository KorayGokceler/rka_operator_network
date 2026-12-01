import type { Job, JobStatus, SolverStage } from '../api/types';
import { STAGES } from './jobStream';

const WEIGHTS: Record<SolverStage, number> = {
  mesh: 0.02,
  fill: 0.12,
  precondition: 0.05,
  solve: 0.68,
  farfield: 0.1,
  write: 0.03,
};

/** Overall 0..1 progress from the current stage and the fraction within that stage. */
export function overallFraction(stage: SolverStage | 'queued' | 'done' | null | undefined, stageFraction: number, status?: JobStatus | null): number {
  if (status === 'completed') return 1;
  if (!stage || stage === 'queued') return 0;
  if (stage === 'done') return 1;
  const idx = STAGES.indexOf(stage);
  if (idx < 0) return 0;
  let acc = 0;
  for (let i = 0; i < idx; i++) acc += WEIGHTS[STAGES[i]];
  acc += WEIGHTS[stage] * Math.max(0, Math.min(1, stageFraction));
  return Math.min(acc, 0.999);
}

/** Overall 0..1 progress of a job from its REST snapshot (`progress.fraction` is overall). */
export function jobFraction(job: Job): number {
  if (job.status === 'completed') return 1;
  const p = job.progress;
  if (!p) return 0;
  if (typeof p.fraction === 'number') return Math.max(0, Math.min(1, p.fraction));
  return 0;
}

export function jobSeconds(job: Job, now = Date.now()): number | null {
  if (job.summary?.seconds != null) return job.summary.seconds;
  if (!job.started_at) return null;
  const start = new Date(job.started_at).getTime();
  const end = job.finished_at ? new Date(job.finished_at).getTime() : now;
  return Math.max(0, (end - start) / 1000);
}
