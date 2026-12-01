import { afterEach, describe, expect, it, vi } from 'vitest';
import * as client from './client';
import type { SocketLike } from './client';

afterEach(() => {
  client.setTransport(null);
  vi.useRealTimers();
});

describe('URL building', () => {
  it('buildQuery skips undefined/null and encodes values', () => {
    expect(client.buildQuery({ a: 1, b: undefined, c: null, d: 'x y' })).toBe('?a=1&d=x%20y');
    expect(client.buildQuery({})).toBe('');
    expect(client.buildQuery(undefined)).toBe('');
  });
  it('apiUrl is relative to /api', () => {
    expect(client.apiUrl('/health')).toBe('/api/health');
    expect(client.apiUrl('jobs', { x: 1 })).toBe('/api/jobs?x=1');
    expect(client.urls.download('j_1')).toBe('/api/jobs/j_1/results/download');
  });
  it('wsUrl switches protocol', () => {
    expect(client.wsUrl('j_1', { protocol: 'http:', host: 'localhost:5173' })).toBe('ws://localhost:5173/api/jobs/j_1/events');
    expect(client.wsUrl('j_1', { protocol: 'https:', host: 'x.org' })).toBe('wss://x.org/api/jobs/j_1/events');
  });
});

describe('requests', () => {
  const fakeFetch = (body: unknown) => vi.fn(async (_u: string, _i?: RequestInit) => new Response(JSON.stringify(body)));

  it('builds query strings for result endpoints', async () => {
    const f = fakeFetch({ ok: 1 });
    client.setTransport({ fetch: f, createSocket: () => { throw new Error('x'); } });
    await client.getRcs('j_9', { tx: 'theta', rx: 'phi', excitation_phi_deg: 30 });
    expect(f.mock.calls[0][0]).toBe('/api/jobs/j_9/results/rcs?tx=theta&rx=phi&excitation_phi_deg=30');
    await client.getEstimate('g_1', 3e8);
    expect(f.mock.calls[1][0]).toBe('/api/geometries/g_1/estimate?frequency_hz=300000000');
  });

  it('POSTs JSON bodies', async () => {
    const f = fakeFetch({ id: 'g_1' });
    client.setTransport({ fetch: f, createSocket: () => { throw new Error('x'); } });
    await client.generateGeometry({ shape: 'sphere', params: { radius: 1 }, mesh: { edge_length_m: 0.1 } });
    const [url, init] = f.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/geometries/generate');
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body)).shape).toBe('sphere');
  });

  it('turns {detail} error bodies into ApiError', async () => {
    client.setTransport({
      fetch: async () => new Response(JSON.stringify({ detail: 'Geometri yok' }), { status: 404 }),
      createSocket: () => { throw new Error('x'); },
    });
    await expect(client.getGeometry('nope')).rejects.toMatchObject({ name: 'ApiError', status: 404, message: 'Geometri yok' });
  });

  it('network failures become ApiError(0)', async () => {
    client.setTransport({ fetch: async () => { throw new TypeError('offline'); }, createSocket: () => { throw new Error('x'); } });
    await expect(client.getHealth()).rejects.toMatchObject({ status: 0 });
  });

  it('parses mesh.bin (u32 Nv, u32 Nt, f32[3Nv], u32[3Nt])', () => {
    const buf = new ArrayBuffer(8 + 3 * 12 + 12);
    const dv = new DataView(buf);
    dv.setUint32(0, 3, true);
    dv.setUint32(4, 1, true);
    const f = new Float32Array(buf, 8, 9);
    f.set([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    new Uint32Array(buf, 8 + 36, 3).set([0, 1, 2]);
    const m = client.parseMeshBin(buf);
    expect(Array.from(m.vertices)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    expect(Array.from(m.triangles)).toEqual([0, 1, 2]);
    expect(() => client.parseMeshBin(buf.slice(0, 20))).toThrow();
  });

  it('getMesh falls back to JSON when mesh.bin is unavailable', async () => {
    const f = vi.fn(async (url: string) =>
      url.endsWith('mesh.bin')
        ? new Response(JSON.stringify({ detail: 'yok' }), { status: 404 })
        : new Response(JSON.stringify({ vertices: [0, 0, 0, 1, 0, 0, 0, 1, 0], triangles: [0, 1, 2] })),
    );
    client.setTransport({ fetch: f, createSocket: () => { throw new Error('x'); } });
    const m = await client.getMesh('g_1');
    expect(m.triangles).toBeInstanceOf(Uint32Array);
    expect(m.vertices).toHaveLength(9);
    expect(f).toHaveBeenCalledTimes(2);
  });
});

class FakeSocket implements SocketLike {
  onopen: SocketLike['onopen'] = null;
  onmessage: SocketLike['onmessage'] = null;
  onclose: SocketLike['onclose'] = null;
  onerror: SocketLike['onerror'] = null;
  closed = false;
  close() {
    this.closed = true;
  }
}

describe('openJobStream reconnection', () => {
  it('reconnects with backoff after an unexpected close and resets state on reopen', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    client.setTransport({
      fetch: async () => new Response('{}'),
      createSocket: () => {
        const s = new FakeSocket();
        sockets.push(s);
        return s;
      },
    });
    const states: string[] = [];
    const events: string[] = [];
    let resets = 0;
    const dispose = client.openJobStream('j_1', {
      onEvent: (e) => events.push(e.event),
      onReset: () => resets++,
      onState: (s) => states.push(s),
    });
    expect(sockets).toHaveLength(1);
    sockets[0].onopen?.({});
    sockets[0].onmessage?.({ data: JSON.stringify({ event: 'start', version: '0', threads: 1 }) });
    expect(states).toEqual(['connecting', 'open']);
    expect(resets).toBe(1);

    sockets[0].onclose?.({}); // dropped
    expect(states.at(-1)).toBe('reconnecting');
    vi.advanceTimersByTime(499);
    expect(sockets).toHaveLength(1);
    vi.advanceTimersByTime(2);
    expect(sockets).toHaveLength(2);
    sockets[1].onopen?.({});
    expect(resets).toBe(2);
    expect(states.at(-1)).toBe('open');

    // second drop without a successful open doubles the delay
    sockets[1].onclose?.({});
    vi.advanceTimersByTime(501);
    expect(sockets).toHaveLength(3);
    sockets[2].onclose?.({}); // failed again, attempt counter keeps growing
    vi.advanceTimersByTime(600);
    expect(sockets).toHaveLength(3);
    vi.advanceTimersByTime(600);
    expect(sockets).toHaveLength(4);

    dispose();
    expect(sockets[3].closed).toBe(true);
    vi.advanceTimersByTime(60000);
    expect(sockets).toHaveLength(4);
  });

  it('does not reconnect once a terminal status was received', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    client.setTransport({
      fetch: async () => new Response('{}'),
      createSocket: () => {
        const s = new FakeSocket();
        sockets.push(s);
        return s;
      },
    });
    const states: string[] = [];
    client.openJobStream('j_1', { onEvent: () => undefined, onReset: () => undefined, onState: (s) => states.push(s) });
    sockets[0].onopen?.({});
    sockets[0].onmessage?.({ data: JSON.stringify({ event: 'status', status: 'completed' }) });
    sockets[0].onclose?.({});
    vi.advanceTimersByTime(30000);
    expect(sockets).toHaveLength(1);
    expect(states.at(-1)).toBe('closed');
  });

  it('does not reconnect after a normal server close (code 1000) or unknown job (4404)', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    client.setTransport({ fetch: async () => new Response('{}'), createSocket: () => { const s = new FakeSocket(); sockets.push(s); return s; } });
    client.openJobStream('j_1', { onEvent: () => undefined, onReset: () => undefined, onState: () => undefined });
    sockets[0].onopen?.({});
    sockets[0].onclose?.({ code: 1000 });
    vi.advanceTimersByTime(30000);
    expect(sockets).toHaveLength(1);
    client.openJobStream('j_2', { onEvent: () => undefined, onReset: () => undefined, onState: () => undefined });
    sockets[1].onclose?.({ code: 4404 });
    vi.advanceTimersByTime(30000);
    expect(sockets).toHaveLength(2);
  });

  it('honours shouldReconnect', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    client.setTransport({ fetch: async () => new Response('{}'), createSocket: () => { const s = new FakeSocket(); sockets.push(s); return s; } });
    client.openJobStream('j_1', { shouldReconnect: () => false, onEvent: () => undefined, onReset: () => undefined, onState: () => undefined });
    sockets[0].onclose?.({ code: 1006 });
    vi.advanceTimersByTime(30000);
    expect(sockets).toHaveLength(1);
  });

  it('ignores malformed frames', () => {
    const sockets: FakeSocket[] = [];
    client.setTransport({ fetch: async () => new Response('{}'), createSocket: () => { const s = new FakeSocket(); sockets.push(s); return s; } });
    const events: string[] = [];
    client.openJobStream('j_1', { onEvent: (e) => events.push(e.event), onReset: () => undefined, onState: () => undefined });
    sockets[0].onopen?.({});
    sockets[0].onmessage?.({ data: 'not json' });
    expect(events).toEqual([]);
  });
});
