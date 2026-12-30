import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { setTransport } from '../api/client';
import type { DemoFamily } from '../api/demo';
import { parseUavMesh } from '../api/uav';
import { absoluteParam } from '../lib/demo';
import { translateBackend } from '../i18n/backend';
import DesignPage from './DesignPage';

vi.mock('./demo/DemoScene', () => ({
  DemoScene: (p: { testId?: string; base: { triangles: Uint32Array }; colors: Uint8Array | null; incidence: { phiDeg: number }; overlay?: unknown }) => (
    <div data-testid={p.testId} data-nt={p.base.triangles.length / 3} data-colored={p.colors ? '1' : '0'} data-phi={p.incidence.phiDeg}>
      {p.overlay as never}
    </div>
  ),
}));
vi.mock('./demo/RcsCutChart', () => ({
  RcsCutChart: (p: { model: { phi_deg: number[] } | null; points: { phi_deg: number[] } | null }) => (
    <div data-testid="chart" data-model={p.model?.phi_deg.length ?? 0} data-points={p.points?.phi_deg.length ?? 0} />
  ),
}));

const RUN = { path: '/m/uav', name: 'uav', match: 'exact' as const, loaded: false, val_loss: 0.1 };
const P = (name: string, group: string, lo: number, hi: number, def: number, unit: string, more = {}) => ({
  name, group, lo, hi, default: def, unit, description: '', display_scale: unit === 'm' ? 1.5 : 1, none_below: null, ...more,
});
const D1 = { span: 2, camera_d: 0, prop_d: 0.2 };
const D2 = { span: 2.2, camera_d: 0.06, prop_d: 0.2 };

function family(models: DemoFamily['models']): DemoFamily {
  return {
    id: 'u1', kind: 'remesh', default_design: 'd1', name: 'İHA, 9.65 GHz', family: 'uav-34-wide', profile: 'uav2', files: [], n_designs: 2,
    n_unknowns: 1000, n_triangles: 0,
    params: [P('span', 'wing', 1.4, 2.6, 2, 'm'), P('prop_d', 'propeller', 0.12, 0.28, 0.2, 'm'), P('camera_d', 'camera', 0, 0.12, 0, 'm', { none_below: 0.035 })],
    frequencies_hz: [9.65e9], phi_deg: Array.from({ length: 901 }, (_, i) => Number((i * 0.2).toFixed(1))), theta_deg: [85],
    polarizations: ['theta', 'phi'], base_mesh: null, base_ready: true, models, other_models: [],
  };
}

function rkad(meta: Record<string, unknown>, parts: [string, string, ArrayBufferView, number][]): ArrayBuffer {
  const head = 2048;
  let off = head;
  const arrays = parts.map(([name, dtype, data, count]) => {
    const a = { name, dtype, count, offset: off };
    off += Math.ceil(data.byteLength / 4) * 4;
    return a;
  });
  const js = new TextEncoder().encode(JSON.stringify({ ...meta, arrays }).padEnd(head - 8, ' '));
  const buf = new Uint8Array(off);
  buf.set([82, 75, 65, 68]);
  new DataView(buf.buffer).setUint32(4, js.length, true);
  buf.set(js, 8);
  parts.forEach(([, , d], i) => buf.set(new Uint8Array(d.buffer, d.byteOffset, d.byteLength), arrays[i].offset));
  return buf.buffer;
}

/** The server's mesh format (demo_uav.encode_mesh, without gzip). `tri` uses the vertices in order of first use. */
function rkam(v: number[], tri: number[], lo: number[], hi: number[]): ArrayBuffer {
  const js = new TextEncoder().encode(JSON.stringify({ n_vertices: v.length / 3, n_triangles: tri.length / 3, lo, hi }));
  const out = [82, 75, 65, 77, js.length, 0, 0, 0, ...js];
  const q = v.map((x, i) => Math.round(((x - lo[i % 3]) / (hi[i % 3] - lo[i % 3])) * 65535));
  out.push(...q.map((x) => x & 255), ...q.map((x) => x >> 8));
  let seen = 0;
  const d = tri.map((t) => {
    const x = seen - t;
    if (t === seen) seen++;
    return x;
  });
  for (let k = 0; k < 4; k++) out.push(...d.map((x) => (x >> (8 * k)) & 255));
  return Uint8Array.from(out).buffer;
}

const REAL = rkam([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1], [0, 1, 2, 2, 1, 3], [0, 0, 0], [1, 1, 1]);
const SOLVED = { phi_deg: [17.4, 90.2], co_dbsm: [-10, -20], cross_dbsm: [-30, -30], current: [true, true] };

interface Server {
  bodies: { url: string; body: Record<string, unknown> }[];
  /** the status the next polls answer */
  job: Record<string, unknown>;
  finished: unknown[];
}

function renderPage(fam: DemoFamily): Server {
  const s: Server = { bodies: [], job: {}, finished: [] };
  const fetch = vi.fn(async (url: string, init?: RequestInit) => {
    const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
    s.bodies.push({ url, body });
    const json = (x: unknown, status = 200) => new Response(JSON.stringify(x), { status });
    if (url === '/api/demo/families') return json({ families: [fam], n_models: fam.models.length, device: 'cpu' });
    const at = url.replace('/api/demo/uav', '');
    if (at.startsWith('/families/u1/designs/')) {
      const id = at.split('/').pop()!;
      return json({ design: id, split: 'val', n_unknowns: 9, params: {}, results: [{ frequency_hz: 9.65e9, pols: { theta: SOLVED, phi: { phi_deg: [], co_dbsm: [], cross_dbsm: [], current: [] } } }] });
    }
    if (at.startsWith('/families/u1/designs')) return json({ designs: [{ id: 'd1', split: 'val', n_unknowns: 9, params: D1 }, { id: 'd2', split: 'train', n_unknowns: 9, params: D2 }] });
    if (at === '/families/u1/finished') return json({ designs: s.finished });
    if (at === '/families/u1/random') return json({ params: { span: 1.7, camera_d: 0.1, prop_d: 0.15 } });
    if (at === '/warm') return json({ model: null });
    if (at === '/check') return json({ ok: true, error: null });
    if (at === '/shape') {
      if ((body.params as typeof D1).prop_d > 0.25) return json({ detail: 'Bu ölçüler birlikte olmuyor: Pervane kuyruk borusuna değiyor' }, 422);
      return new Response(rkad({}, [['vertices', 'f32', new Float32Array(9).map((_, i) => i), 9], ['triangles', 'u32', new Uint32Array([0, 1, 2]), 3]]));
    }
    if (at === '/compute') {
      s.job = { id: 'j1', key: 'k1', design: null, model: body.model, state: 'running', stage: 'mesh', fraction: 0.4, error: null, ready: false, n_unknowns: null, stages: {}, cut: null, ...s.job };
      return json(s.job);
    }
    if (at === '/jobs/j1') return json(s.job);
    if (at === '/jobs/j1/cancel') return json((s.job = { ...s.job, state: 'cancelled' }));
    if (at === '/meshes/k1.bin') return new Response(REAL);
    if (at === '/current') {
      const cur = { max: 2, min: 0, unit: 'A/m', theta_deg: 85, phi_deg: body.phi_deg, pol: body.pol };
      const known = (s.finished[0] as { design: string | null }).design && SOLVED.phi_deg.includes(body.phi_deg as number);
      const c = new Uint16Array([0x3c00, 0x3800]);
      return new Response(
        rkad(
          { key: 'k1', design: known ? 'd1' : null, frequency_hz: 9.65e9, phi_deg: body.phi_deg, theta_deg: 85, pol: body.pol, sigma_dbsm: body.model ? -12.3 : null,
            model: body.model ? { path: body.model, name: 'uav', device: 'cpu' } : null, current: body.model ? cur : null,
            reference: known ? { design: 'd1', split: 'val', sigma_dbsm: -10, current: cur } : null,
            diff: known && body.model ? { available: true, reason: null, max: 1, min: 0, phi_deg: body.phi_deg, rel_l2: 0.25, coef_rel_l2: 0.3 } : null,
            timings: { total_ms: 5, model_ms: 4 } },
          [...(body.model ? [['current', 'f16', c, 2]] : []), ...(known ? [['ref_current', 'f16', c, 2]] : []), ...(known && body.model ? [['diff_current', 'f16', c, 2]] : [])] as [string, string, ArrayBufferView, number][],
        ),
      );
    }
    return json({}, 404);
  });
  setTransport({ fetch, createSocket: () => { throw new Error('x'); } });
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <DesignPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return s;
}

const slide = (name: string, value: number) => fireEvent.change(screen.getByTestId(`demo-param-${name}`), { target: { value: String(value) } });
const calls = (s: Server, path: string) => s.bodies.filter((b) => b.url === `/api/demo/uav${path}`).map((b) => b.body);

afterEach(() => setTransport(null));

describe('live design of the UAV', () => {
  it('opens with a design of the data set, its groups and real dimensions', async () => {
    const s = renderPage(family([RUN]));
    expect(await screen.findByTestId('demo-viewer')).toHaveAttribute('data-colored', '0');
    expect(screen.getByTestId('uav-preview-note')).toHaveTextContent('Kaba şekil; akım hesaplanmadı');
    expect(screen.getByTestId('uav-start')).toHaveValue('d1');
    expect(within(screen.getByTestId('uav-group-wing')).getByText('3.00 m')).toBeInTheDocument();
    expect(within(screen.getByTestId('uav-group-propeller')).getByText('300 mm')).toBeInTheDocument();
    expect(within(screen.getByTestId('uav-group-camera')).getByText('yok')).toBeInTheDocument();
    // the first angle is one the solver has solved, the closest to the start value 30
    await waitFor(() => expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-phi', '17.4'));
    expect(screen.getByTestId('chart')).toHaveAttribute('data-points', '2');
    expect(calls(s, '/compute')).toHaveLength(0);
  });

  it('shape requests follow the sliders; an invalid combination keeps the last shape and blocks the button', async () => {
    const s = renderPage(family([RUN]));
    await screen.findByTestId('demo-viewer');
    slide('span', 2.4);
    await waitFor(() => expect((calls(s, '/shape').at(-1)!.params as typeof D1).span).toBe(2.4));
    slide('prop_d', 0.28);
    expect(await screen.findByTestId('uav-invalid')).toHaveTextContent('Pervane kuyruk borusuna değiyor');
    expect(screen.getByTestId('uav-last-valid')).toHaveTextContent('Son geçerli şekil gösteriliyor.');
    expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-nt', '1');
    expect(screen.getByTestId('uav-compute')).toBeDisabled();
    fireEvent.click(screen.getByTestId('demo-reset'));
    await waitFor(() => expect(screen.queryByTestId('uav-invalid')).toBeNull());
    expect(screen.getByTestId('uav-compute')).toBeEnabled();
  });

  it('computes a design: stages, then the current on the real mesh with the solver result beside it', async () => {
    const s = renderPage(family([RUN]));
    await waitFor(() => expect(screen.getByTestId('uav-compute')).toBeEnabled());
    fireEvent.click(screen.getByTestId('uav-compute'));
    expect(await screen.findByTestId('uav-progress')).toHaveTextContent('Gerçek ağ kuruluyor');
    expect(calls(s, '/compute')[0]).toMatchObject({ family: 'u1', model: '/m/uav', params: D1, pol: 'theta', step_deg: 5 });
    s.finished = [{ key: 'k1', design: 'd1', n_unknowns: 997830, runs: ['/m/uav'], params: D1 }];
    const cut = { phi_deg: [0, 17.4, 90.2], co_dbsm: [1, 2, 3], cross_dbsm: [0, 0, 0], frequency_hz: 9.65e9, pol: 'theta', done: 3, total: 10 };
    s.job = { ...s.job, ready: true, stage: 'cut', n_unknowns: 997830, cut };
    await waitFor(() => expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-colored', '1'), { timeout: 3000 });
    expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-nt', '2');
    expect(screen.getByTestId('demo-ref-viewer')).toHaveTextContent('Çözücü · d1');
    expect(screen.getByTestId('uav-progress')).toHaveTextContent('RCS kesiti hesaplanıyor · 3 / 10');
    s.job = { ...s.job, state: 'done', cut: { ...cut, done: 10 } };
    expect(await screen.findByTestId('uav-finished', {}, { timeout: 3000 })).toHaveTextContent('997.830');
    expect(screen.getByTestId('demo-sigma')).toHaveTextContent('φ 17.4°: −12.3 dBsm · çözücü −10.0 dBsm');
    expect(screen.queryByTestId('uav-compute')).toBeNull();
    expect(calls(s, '/compute')).toHaveLength(1);

    fireEvent.click(screen.getByTestId('demo-diff-open'));
    expect(await screen.findByTestId('demo-diff-stats')).toHaveTextContent('Göreli hata (yüzey L2): %25.0');
    fireEvent.click(screen.getByTestId('demo-diff-close'));

    // another polarisation of the same design only needs a new cut: it starts by itself
    s.job = {};
    fireEvent.click(screen.getByRole('button', { name: 'φ (yatay)', hidden: true }));
    await waitFor(() => expect(calls(s, '/compute')).toHaveLength(2));
    expect(calls(s, '/compute')[1]).toMatchObject({ pol: 'phi', params: D1 });

    // moving a slider goes back to the grey preview, never to the current of another shape
    slide('span', 2.4);
    await waitFor(() => expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-colored', '0'));
    expect(screen.getByTestId('uav-compute')).toBeInTheDocument();
  });

  it('cancels a job and offers the button again', async () => {
    const s = renderPage(family([RUN]));
    await waitFor(() => expect(screen.getByTestId('uav-compute')).toBeEnabled());
    fireEvent.click(screen.getByTestId('uav-compute'));
    fireEvent.click(await screen.findByTestId('uav-cancel'));
    await waitFor(() => expect(screen.getByTestId('uav-compute')).toBeEnabled());
    expect(screen.getByText('Hesap durduruldu.')).toBeInTheDocument();
    expect(s.bodies.some((b) => b.url.endsWith('/jobs/j1/cancel'))).toBe(true);
  });

  it('a stopped RCS cut is marked as incomplete and can be continued', async () => {
    const s = renderPage(family([RUN]));
    await waitFor(() => expect(screen.getByTestId('uav-compute')).toBeEnabled());
    const cut = { phi_deg: [0, 17.4], co_dbsm: [1, 2], cross_dbsm: [0, 0], frequency_hz: 9.65e9, pol: 'theta', done: 2, total: 38 };
    s.finished = [{ key: 'k1', design: 'd1', n_unknowns: 9, runs: ['/m/uav'], params: D1 }];
    s.job = { ready: true, stage: 'cut', cut };
    fireEvent.click(screen.getByTestId('uav-compute'));
    await waitFor(() => expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-colored', '1'));
    fireEvent.click(screen.getByTestId('uav-cancel'));
    expect(await screen.findByTestId('uav-partial')).toHaveTextContent('RCS kesiti yarım: 2 / 38 açı');
    expect(calls(s, '/compute')).toHaveLength(1);
    s.job = { ready: true, stage: 'cut', state: 'done', cut: { ...cut, done: 38 } };
    fireEvent.click(screen.getByTestId('uav-resume'));
    await waitFor(() => expect(screen.queryByTestId('uav-partial')).toBeNull());
    expect(calls(s, '/compute')).toHaveLength(2);
  });

  it('without a model it says so and shows solver results of data set designs only', async () => {
    const s = renderPage(family([]));
    expect(await screen.findByTestId('demo-no-model')).toHaveTextContent('Bu veri seti için eğitilmiş model henüz yok.');
    const button = screen.getByTestId('uav-compute');
    expect(button).toHaveTextContent('Çözücü sonucunu göster');
    await waitFor(() => expect(button).toBeEnabled());
    s.finished = [{ key: 'k1', design: 'd1', n_unknowns: 9, runs: [], params: D1 }];
    s.job = { state: 'done', ready: true, design: 'd1' };
    fireEvent.click(button);
    await waitFor(() => expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-colored', '1'));
    expect(screen.getByTestId('demo-viewer')).toHaveTextContent('Çözücü · d1');
    expect(screen.queryByTestId('demo-ref-viewer')).toBeNull();
    expect(calls(s, '/compute')[0].model).toBeNull();
    fireEvent.click(screen.getByTestId('demo-random'));
    await waitFor(() => expect(screen.getByTestId('demo-viewer')).toHaveAttribute('data-colored', '0'));
    expect(await screen.findByTestId('uav-compute')).toBeDisabled();
    expect(screen.getByText('Kendi tasarımınızın akımı ancak bir modelle hesaplanır.')).toBeInTheDocument();
  });
});

describe('helpers of the UAV page', () => {
  it('decodes the compact mesh', () => {
    const m = parseUavMesh(rkam([0, 0, 0, 2, 0, 0, 0, 1, 0, 2, 1, 4], [0, 1, 2, 2, 1, 3], [0, 0, 0], [2, 1, 4]));
    expect(Array.from(m.triangles)).toEqual([0, 1, 2, 2, 1, 3]);
    Array.from(m.vertices).forEach((x, i) => expect(x).toBeCloseTo([0, 0, 0, 2, 0, 0, 0, 1, 0, 2, 1, 4][i], 6));
    expect(() => parseUavMesh(new ArrayBuffer(4))).toThrow();
  });

  it('writes dimensions of the finished model', () => {
    expect(absoluteParam(2, { unit: 'm', hi: 2.6, display_scale: 1.5 })).toBe('3.00 m');
    expect(absoluteParam(0.1, { unit: 'm', hi: 0.3, display_scale: 1.5 })).toBe('150 mm');
    expect(absoluteParam(-0.04, { unit: 'deg', hi: 8 })).toBe('0.0°');
    expect(absoluteParam(-3.2, { unit: 'deg', hi: 8 })).toBe('−3.2°');
    expect(absoluteParam(0.45, { unit: '-', hi: 1 })).toBe('45.0 %');
    expect(absoluteParam(1.234, { unit: 'factor', hi: 1.8 })).toBe('1.23');
    expect(absoluteParam(0.02, { unit: 'm', hi: 0.12, none_below: 0.035 })).toBeNull();
  });

  it('translates the messages of the server', () => {
    expect(translateBackend('Bu ölçüler birlikte olmuyor: Pervane kuyruk borusuna değiyor; Kuyruk gövdeye çok yakın')).toBe(
      'These dimensions do not fit together: The propeller hits the tail boom; The tail is too close to the fuselage',
    );
    expect(translateBackend('İHA, 9.65 GHz')).toBe('UAV, 9.65 GHz');
  });
});
