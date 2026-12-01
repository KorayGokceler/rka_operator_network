import { describe, expect, it } from 'vitest';
import { initialJobStream, reduceJobEvents } from './jobStream';
import { jobFraction, overallFraction } from './jobProgress';
import type { Job, SolverEvent } from '../api/types';

const events: SolverEvent[] = [
  { event: 'status', status: 'running' },
  { event: 'start', version: '0.1.0', threads: 4 },
  { event: 'mesh', n_vertices: 10, n_triangles: 20, n_unknowns: 30, closed: true, max_edge_wavelengths: 0.1, bbox_min: [0, 0, 0], bbox_max: [1, 1, 1] },
  { event: 'setup', method: 'mom', formulation: 'CFIE', memory_bytes: 1000 },
  { event: 'stage', stage: 'fill', message: 'x' },
  { event: 'progress', stage: 'fill', fraction: 0.5 },
  { event: 'stage', stage: 'solve' },
  { event: 'iteration', excitation: 0, n_excitations: 2, iteration: 1, residual: 0.5 },
  { event: 'iteration', excitation: 0, n_excitations: 2, iteration: 2, residual: 0.05 },
  { event: 'excitation_done', excitation: 0, n_excitations: 2, iterations: 2, residual: 0.05, seconds: 1 },
  { event: 'iteration', excitation: 1, n_excitations: 2, iteration: 1, residual: 0.4 },
];

describe('reduceJobEvents', () => {
  it('tracks stages, mesh/setup and current-excitation history', () => {
    const s = reduceJobEvents(events);
    expect(s.status).toBe('running');
    expect(s.stage).toBe('solve');
    expect(s.doneStages).toEqual(['mesh', 'fill', 'precondition']);
    expect(s.mesh?.n_unknowns).toBe(30);
    expect(s.setup?.method).toBe('mom');
    expect(s.excitation).toBe(1);
    expect(s.nExcitations).toBe(2);
    expect(s.history).toEqual([{ it: 1, res: 0.4 }]); // reset on the new excitation
    expect(s.completed).toHaveLength(1);
    expect(s.eventCount).toBe(events.length);
  });

  it('done / error / status terminal events', () => {
    const done = reduceJobEvents([...events, { event: 'done', output: '/x.h5', seconds: 3, peak_memory_bytes: 5 }, { event: 'status', status: 'completed' }]);
    expect(done.result?.seconds).toBe(3);
    expect(done.status).toBe('completed');
    expect(done.doneStages).toHaveLength(6);
    const err = reduceJobEvents([...events, { event: 'error', message: 'boom' }, { event: 'status', status: 'failed' }]);
    expect(err.error).toBe('boom');
    expect(err.status).toBe('failed');
  });

  it('is pure: does not mutate the input state', () => {
    const before = JSON.stringify(initialJobStream);
    reduceJobEvents(events);
    expect(JSON.stringify(initialJobStream)).toBe(before);
  });
});

describe('overallFraction', () => {
  it('is monotonic in stage order and 1 when completed', () => {
    const a = overallFraction('fill', 0.5);
    const b = overallFraction('solve', 0);
    const c = overallFraction('solve', 0.5);
    expect(a).toBeLessThan(b);
    expect(b).toBeLessThan(c);
    expect(overallFraction('write', 1, 'completed')).toBe(1);
    expect(overallFraction(null, 0)).toBe(0);
  });
});

describe('jobFraction (REST snapshot: progress.fraction is overall)', () => {
  const base = { id: 'j', geometry_id: 'g', name: 'n', created_at: '', started_at: null, finished_at: null, config: {}, mesh_info: null, setup_info: null, error: null, summary: null } as unknown as Job;
  it('uses the overall fraction, 1 when completed, tolerates stage "done"/"queued"', () => {
    expect(jobFraction({ ...base, status: 'running', progress: { stage: 'solve', fraction: 0.4, stage_fraction: 0.2 } })).toBe(0.4);
    expect(jobFraction({ ...base, status: 'completed', progress: { stage: 'done', fraction: 1 } })).toBe(1);
    expect(jobFraction({ ...base, status: 'queued', progress: { stage: 'queued', fraction: 0 } })).toBe(0);
    expect(jobFraction({ ...base, status: 'running', progress: null })).toBe(0);
    expect(overallFraction('done', 0)).toBe(1);
    expect(overallFraction('queued', 0.5)).toBe(0);
  });
});
