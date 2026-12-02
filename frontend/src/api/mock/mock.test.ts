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

describe('mock RCS slicing and generation frequency', () => {
  async function postJson<T>(t: ReturnType<typeof createMockTransport>, path: string, body: unknown, ms = 600): Promise<T> {
    const p = t.fetch(path, { method: 'POST', body: JSON.stringify(body) });
    await vi.advanceTimersByTimeAsync(ms);
    return (await p).json() as Promise<T>;
  }
  type Rcs = { theta_deg: number[]; phi_deg: number[]; sigma_dbsm: number[] };

  it('remembers the mesh frequency of geometries generated by frequency (null otherwise)', async () => {
    const t = createMockTransport();
    const g = await postJson<{ id: string; mesh_frequency_hz: number | null; elements_per_wavelength: number | null }>(t, '/api/geometries/generate', {
      shape: 'sphere', params: { radius: 0.5 }, mesh: { frequency_hz: 1e9, elements_per_wavelength: 6 },
    });
    expect(g.mesh_frequency_hz).toBe(1e9);
    expect(g.elements_per_wavelength).toBe(6);
    const e = await postJson<{ mesh_frequency_hz: number | null }>(t, '/api/geometries/generate', { shape: 'sphere', params: { radius: 0.5 }, mesh: { edge_length_m: 0.2 } });
    expect(e.mesh_frequency_hz).toBeNull();
    const list = await getJson<{ id: string; mesh_frequency_hz?: number | null }[]>(t, '/api/geometries');
    expect(list.find((x) => x.id === g.id)?.mesh_frequency_hz).toBe(1e9);
  });

  it('φ sweep at fixed θ returns every φ; θ-cut and φ-cut slice a grid like the backend', async () => {
    const t = createMockTransport();
    const geoms = await getJson<{ id: string; shape?: string }[]>(t, '/api/geometries');
    const gid = geoms.find((g) => g.shape === 'plate')!.id;
    const mk = (excitation: unknown) =>
      postJson<Job>(t, '/api/jobs', { geometry_id: gid, config: { frequency_hz: 3e8, excitation: { mode: 'monostatic', polarizations: ['theta'], ...(excitation as object) } } });
    const sweep = await mk({ theta_deg: 90, phi_deg: { start: 0, stop: 180, step: 30 } });
    const grid = await mk({ theta_deg: { start: 0, stop: 60, step: 30 }, phi_deg: { start: 0, stop: 90, step: 45 } });
    await vi.advanceTimersByTimeAsync(600_000);

    const all = await getJson<Rcs>(t, `/api/jobs/${sweep.id}/results/rcs?tx=theta&rx=theta`);
    expect(all.theta_deg).toEqual([90, 90, 90, 90, 90, 90, 90]);
    expect(all.phi_deg).toEqual([0, 30, 60, 90, 120, 150, 180]);
    expect(all.sigma_dbsm).toHaveLength(7);
    const same = await getJson<Rcs>(t, `/api/jobs/${sweep.id}/results/rcs?tx=theta&rx=theta&excitation_theta_deg=90`);
    expect(same.phi_deg).toEqual(all.phi_deg);

    const phiCut = await getJson<Rcs>(t, `/api/jobs/${grid.id}/results/rcs?tx=theta&rx=theta&excitation_phi_deg=45`);
    expect(phiCut.theta_deg).toEqual([0, 30, 60]);
    expect(phiCut.phi_deg).toEqual([45, 45, 45]);
    const thetaCut = await getJson<Rcs>(t, `/api/jobs/${grid.id}/results/rcs?tx=theta&rx=theta&excitation_theta_deg=30`);
    expect(thetaCut.theta_deg).toEqual([30, 30, 30]);
    expect(thetaCut.phi_deg).toEqual([0, 45, 90]);
    const dflt = await getJson<Rcs>(t, `/api/jobs/${grid.id}/results/rcs?tx=theta&rx=theta`);
    expect(dflt.phi_deg).toEqual([0, 0, 0]);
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

describe('mock CAD upload', () => {
  const upload = async (t: ReturnType<typeof createMockTransport>, name: string, fields: Record<string, string>) => {
    const form = new FormData();
    form.append('file', new File(['x'], name));
    for (const [k, v] of Object.entries(fields)) form.append(k, v);
    const p = t.fetch('/api/geometries/upload', { method: 'POST', body: form });
    await vi.advanceTimersByTimeAsync(1000);
    return p;
  };
  it('accepts IGES with edge length and scale and returns a cad_report', async () => {
    const t = createMockTransport();
    const r = await upload(t, 'wing.IGS', { edge_length_m: '0.5', scale: '2' });
    expect(r.status).toBe(200);
    const first = (await r.json()) as import('../types').Geometry;
    // the upload answers at once; import / healing / meshing "run" in the background
    expect(first.status).toBe('processing');
    expect(first.cad_report ?? null).toBeNull();
    await vi.advanceTimersByTimeAsync(5000);
    const p2 = t.fetch(`/api/geometries/${first.id}`);
    await vi.advanceTimersByTimeAsync(100);
    const g = (await (await p2).json()) as import('../types').Geometry;
    expect(g.status).toBe('ready');
    expect(g.cad_report?.format).toBe('IGES');
    expect(g.cad_report?.scale).toBe(2);
    expect(g.closed).toBe(true);
    expect(g.bbox_max[0] - g.bbox_min[0]).toBeCloseTo(4, 3);
  });
  it('requires a positive edge length for CAD and a positive scale', async () => {
    const t = createMockTransport();
    expect((await upload(t, 'a.step', {})).status).toBe(422);
    expect((await upload(t, 'a.stp', { edge_length_m: '0.5', scale: '0' })).status).toBe(422);
  });
});

describe('mock async geometry processing', () => {
  const cadForm = (name = 'duct.igs') => {
    const form = new FormData();
    form.append('file', new File(['x'], name));
    form.append('edge_length_m', '0.5');
    form.append('scale', '1');
    return form;
  };
  const call = async (t: ReturnType<typeof createMockTransport>, path: string, init?: RequestInit, ms = 500) => {
    const p = t.fetch(path, init);
    await vi.advanceTimersByTimeAsync(ms);
    return p;
  };

  it('CAD upload returns at once as processing, then becomes ready; mesh endpoints answer 409 meanwhile', async () => {
    const t = createMockTransport();
    const res = await call(t, '/api/geometries/upload', { method: 'POST', body: cadForm() });
    const g = (await res.json()) as { id: string; status: string; progress: { stage: string } };
    expect(res.status).toBe(200);
    expect(g.status).toBe('processing');
    const mesh = await call(t, `/api/geometries/${g.id}/mesh.bin`);
    expect(mesh.status).toBe(409);
    expect(((await mesh.json()) as { detail: string }).detail).toMatch(/işleniyor/);
    const job = await call(t, '/api/jobs', { method: 'POST', body: JSON.stringify({ geometry_id: g.id, config: { frequency_hz: 3e8 } }) });
    expect(job.status).toBe(409);
    await vi.advanceTimersByTimeAsync(1500);
    const mid = (await (await call(t, `/api/geometries/${g.id}`)).json()) as { status: string; progress: { fraction: number } };
    expect(mid.status).toBe('processing');
    expect(mid.progress.fraction).toBeGreaterThan(0);
    await vi.advanceTimersByTimeAsync(5000);
    const done = (await (await call(t, `/api/geometries/${g.id}`)).json()) as { status: string; n_triangles: number; cad_report: { from_cache: boolean } };
    expect(done.status).toBe('ready');
    expect(done.n_triangles).toBeGreaterThan(0);
    expect(done.cad_report.from_cache).toBe(false);
    expect((await call(t, `/api/geometries/${g.id}/mesh.bin`)).status).toBe(200);
  });

  it('remesh re-processes a CAD geometry (from the cache) and 422s for plain meshes', async () => {
    const t = createMockTransport();
    const up = (await (await call(t, '/api/geometries/upload', { method: 'POST', body: cadForm('a.step') })).json()) as { id: string };
    await vi.advanceTimersByTimeAsync(5000);
    const busy = await call(t, `/api/geometries/${up.id}/remesh`, { method: 'POST', body: JSON.stringify({ edge_length_m: 0.25 }) });
    expect(busy.status).toBe(200);
    expect(((await busy.json()) as { status: string }).status).toBe('processing');
    const again = await call(t, `/api/geometries/${up.id}/remesh`, { method: 'POST', body: JSON.stringify({ edge_length_m: 0.25 }) });
    expect(again.status).toBe(409);
    await vi.advanceTimersByTimeAsync(4000);
    const done = (await (await call(t, `/api/geometries/${up.id}`)).json()) as { status: string; edge_length_m: number; cad_report: { from_cache: boolean } };
    expect(done).toMatchObject({ status: 'ready', edge_length_m: 0.25 });
    expect(done.cad_report.from_cache).toBe(true);
    // a generated sphere can be re-meshed by frequency; a bad body is rejected
    const geoms = (await (await call(t, '/api/geometries')).json()) as { id: string; source: string; shape?: string }[];
    const sphere = geoms.find((g) => g.shape === 'sphere')!;
    const r = await call(t, `/api/geometries/${sphere.id}/remesh`, { method: 'POST', body: JSON.stringify({ frequency_hz: 3e8, elements_per_wavelength: 10 }) });
    expect(((await r.json()) as { status: string }).status).toBe('processing');
    const bad = await call(t, `/api/geometries/${up.id}/remesh`, { method: 'POST', body: JSON.stringify({}) });
    expect(bad.status).toBe(422);
  });
});
