import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createMockTransport } from './server';
import type { Job, SolverEvent } from '../types';
import { reduceJobEvents } from '../../lib/jobStream';
import { icosphere, meshStats, generateShape } from './meshgen';
import { openJobStream, setTransport } from '../client';

async function getJson<T>(t: ReturnType<typeof createMockTransport>, path: string): Promise<T> {
  const p = t.fetch(path);
  await vi.advanceTimersByTimeAsync(200);
  return (await p).json() as Promise<T>;
}

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
  setTransport(null);
});

describe('mock mesh generators', () => {
  it('icosphere is closed, outward and has the right counts', () => {
    const m = icosphere(2, 2);
    const s = meshStats(m);
    expect(s.n_triangles).toBe(20 * 16);
    expect(s.n_vertices).toBe(10 * 16 + 2);
    expect(s.closed).toBe(true);
    expect(s.bbox_max[0]).toBeGreaterThan(1.8);
  });
  it('plate is open, cube/cylinder/ogive/cone_sphere are closed', () => {
    expect(meshStats(generateShape('plate', { length: 1, width: 1 }, 0.25)).closed).toBe(false);
    for (const shape of ['cube', 'cylinder', 'ogive', 'double_ogive', 'almond', 'cone_sphere']) {
      const s = meshStats(generateShape(shape, {}, 0.2));
      expect(s.closed, shape).toBe(true);
      expect(s.n_triangles, shape).toBeGreaterThan(50);
    }
  });
});

describe('mock REST API', () => {
  it('serves health, shapes, geometries with contract fields', async () => {
    const t = createMockTransport();
    const h = await getJson<{ solver: string; status: string }>(t, '/api/health');
    expect(h).toMatchObject({ status: 'ok', solver: 'mock' });
    const shapes = await getJson<{ shape: string; params: unknown[] }[]>(t, '/api/geometries/shapes');
    expect(shapes.map((s) => s.shape)).toContain('sphere');
    const geoms = await getJson<{ id: string; n_triangles: number; closed: boolean }[]>(t, '/api/geometries');
    expect(geoms.length).toBeGreaterThanOrEqual(3);
    expect(geoms[0]).toHaveProperty('bbox_min');
    const meshP = t.fetch(`/api/geometries/${geoms[0].id}/mesh.bin`);
    await vi.advanceTimersByTimeAsync(200);
    const buf = await (await meshP).arrayBuffer();
    expect(new DataView(buf).getUint32(4, true)).toBe(geoms[0].n_triangles);
  });

  it('result endpoints require a completed job and honour the contract shapes', async () => {
    const t = createMockTransport();
    const jobs = await getJson<Job[]>(t, '/api/jobs');
    const running = jobs.find((j) => j.status === 'running')!;
    const done = jobs.filter((j) => j.status === 'completed');
    expect(running).toBeTruthy();
    expect(done.length).toBe(2);
    const p = t.fetch(`/api/jobs/${running.id}/results/rcs?tx=theta&rx=theta`);
    await vi.advanceTimersByTimeAsync(200);
    expect((await p).status).toBe(409);

    const bi = done.find((j) => j.config.excitation.mode === 'bistatic')!;
    const rcs = await getJson<{ mode: string; theta_deg: number[]; sigma_dbsm: number[]; incidence: object }>(
      t,
      `/api/jobs/${bi.id}/results/rcs?tx=theta&rx=theta&incidence_index=0`,
    );
    expect(rcs.mode).toBe('bistatic');
    expect(rcs.theta_deg).toHaveLength(181);
    expect(rcs.sigma_dbsm).toHaveLength(181);

    const cur = await getJson<{ available: number[]; magnitude: number[]; min: number; max: number }>(t, `/api/jobs/${bi.id}/results/currents?excitation=0`);
    expect(cur.available).toEqual([0]);
    expect(cur.max).toBeGreaterThan(cur.min);

    const conv = await getJson<{ excitations: { index: number; residuals: number[]; iterations: number }[] }>(t, `/api/jobs/${bi.id}/results/convergence`);
    expect(conv.excitations).toHaveLength(2);
    expect(conv.excitations[0].residuals).toHaveLength(conv.excitations[0].iterations);

    const mie = await getJson<{ theta_deg: number[]; sigma_theta_theta_dbsm: number[] }>(
      t,
      '/api/reference/mie?radius_m=1&frequency_hz=3e8&mode=bistatic&phi_deg=0&theta_start=0&theta_stop=180&theta_step=1',
    );
    expect(mie.theta_deg).toHaveLength(181);
    // mock "numerical" result stays close to Mie (it is generated from it + tiny noise)
    const maxDiff = Math.max(...rcs.sigma_dbsm.map((v, i) => Math.abs(v - mie.sigma_theta_theta_dbsm[i])));
    expect(maxDiff).toBeLessThan(0.5);
  });

  it('creating a job returns a queued/running Job and unknown geometries 404', async () => {
    const t = createMockTransport();
    const geoms = await getJson<{ id: string }[]>(t, '/api/geometries');
    const p = t.fetch('/api/jobs', {
      method: 'POST',
      body: JSON.stringify({ geometry_id: geoms[0].id, name: 'x', config: { frequency_hz: 3e8, excitation: { mode: 'monostatic', theta_deg: 0, phi_deg: 0, polarizations: ['theta'] } } }),
    });
    await vi.advanceTimersByTimeAsync(400);
    const job = (await (await p).json()) as Job;
    expect(job.id).toMatch(/^j_/);
    expect(['queued', 'running']).toContain(job.status);
    expect(job.config.solver.tol).toBe(1e-3); // defaults filled in
    const bad = t.fetch('/api/jobs', { method: 'POST', body: JSON.stringify({ geometry_id: 'g_none', config: { frequency_hz: 3e8 } }) });
    await vi.advanceTimersByTimeAsync(400);
    expect((await bad).status).toBe(404);
  });
});

describe('mock WebSocket replay', () => {
  it('replays past events, streams live ones in order and finishes with a terminal status', async () => {
    const t = createMockTransport();
    setTransport(t);
    const jobs = await getJson<Job[]>(t, '/api/jobs');
    const bi = jobs.find((j) => j.status === 'completed' && j.config.excitation.mode === 'bistatic')!;

    const events: SolverEvent[] = [];
    let state = 'connecting';
    let resets = 0;
    openJobStream(bi.id, { onEvent: (e) => events.push(e), onReset: () => resets++, onState: (s) => (state = s) });
    await vi.advanceTimersByTimeAsync(1000);
    expect(state === 'open' || state === 'closed').toBe(true);
    expect(resets).toBe(1);
    // a completed job is replayed in full immediately
    expect(events[0]).toEqual({ event: 'status', status: 'running' });
    const names = events.map((e) => e.event);
    expect(names).toContain('mesh');
    expect(names).toContain('setup');
    expect(names).toContain('done');
    expect(events.at(-1)).toEqual({ event: 'status', status: 'completed' });
    expect(names.indexOf('mesh')).toBeLessThan(names.indexOf('setup'));
    const folded = reduceJobEvents(events);
    expect(folded.status).toBe('completed');
    expect(folded.completed).toHaveLength(2);
  });

  it('a running job streams live: replay of the past then new events as time passes', async () => {
    const t = createMockTransport();
    setTransport(t);
    const jobs = await getJson<Job[]>(t, '/api/jobs');
    const run = jobs.find((j) => j.status === 'running')!;
    const events: SolverEvent[] = [];
    openJobStream(run.id, { onEvent: (e) => events.push(e), onReset: () => undefined, onState: () => undefined });
    await vi.advanceTimersByTimeAsync(500);
    const early = events.length;
    expect(early).toBeGreaterThan(0);
    await vi.advanceTimersByTimeAsync(8000);
    expect(events.length).toBeGreaterThan(early + 20);
    const folded = reduceJobEvents(events);
    expect(folded.stage).toBe('solve');
    expect(folded.excitation).toBeGreaterThan(0);
    expect(folded.status).toBe('running');
    // events are delivered in non-decreasing excitation order
    const exc = events.filter((e) => e.event === 'iteration').map((e) => (e as { excitation: number }).excitation);
    expect([...exc].sort((a, b) => a - b)).toEqual(exc);
  });

  it('cancelling (DELETE) a running job ends the stream with status cancelled', async () => {
    const t = createMockTransport();
    setTransport(t);
    const jobs = await getJson<Job[]>(t, '/api/jobs');
    const run = jobs.find((j) => j.status === 'running')!;
    const events: SolverEvent[] = [];
    openJobStream(run.id, { onEvent: (e) => events.push(e), onReset: () => undefined, onState: () => undefined });
    await vi.advanceTimersByTimeAsync(3000);
    const del = t.fetch(`/api/jobs/${run.id}`, { method: 'DELETE' });
    await vi.advanceTimersByTimeAsync(300);
    await del;
    await vi.advanceTimersByTimeAsync(500);
    expect(events.at(-1)).toEqual({ event: 'status', status: 'cancelled' });
    const j = await getJson<Job>(t, `/api/jobs/${run.id}`);
    expect(j.status).toBe('cancelled');
  });
});
