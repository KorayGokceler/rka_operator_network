import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { setTransport } from '../api/client';
import type { DemoFamily } from '../api/demo';
import DemoPage from './DemoPage';

vi.mock('./demo/DemoScene', () => ({
  DemoScene: (p: { testId?: string; vertices: Float32Array | null; colors: Uint8Array | null; overlay?: unknown }) => (
    <div data-testid={p.testId} data-nv={p.vertices?.length ?? 0} data-colored={p.colors ? '1' : '0'}>
      {p.overlay as never}
    </div>
  ),
}));
vi.mock('./demo/RcsCutChart', () => ({
  RcsCutChart: (p: { band?: { db: number[]; label: string } | null }) => <div data-testid="rcs-chart-mock" data-band={p.band ? `${p.band.label}: ${p.band.db.join(',')}` : ''} />,
}));

const PARAMS = [
  { name: 'sweep_deg', lo: -8, hi: 8, default: 0, unit: 'deg', description: '' },
  { name: 'span_scale', lo: -0.12, hi: 0.12, default: 0, unit: '-', description: '' },
];

function family(models: DemoFamily['models']): DemoFamily {
  return {
    id: 'fam1', name: 'mini', family: 'f', profile: 'mini', files: [], n_designs: 3, n_unknowns: 3, n_triangles: 1,
    params: PARAMS, frequencies_hz: [2e9, 2.5e9], phi_deg: [0, 90, 180], theta_deg: [90], polarizations: ['theta', 'phi'],
    base_mesh: '/api/demo/families/fam1/mesh.bin', base_ready: true, models, other_models: [],
  };
}

/** "RKAD" payload (backend/app/demo.py pack) with vertices f32, an optional f16 current and, with `withRef`,
 * ref_vertices / ref_current / diff_current (1 triangle each). */
function payload(meta: Record<string, unknown>, withCurrent: boolean, withRef = false): ArrayBuffer {
  const v = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const c = new Uint16Array([0x3c00, 0]); // 1 triangle (+ padding to 4 bytes)
  const head = 1024;
  const parts: { name: string; dtype: string; count: number; data: Uint8Array }[] = [
    { name: 'vertices', dtype: 'f32', count: 9, data: new Uint8Array(v.buffer) },
  ];
  if (withCurrent) parts.push({ name: 'current', dtype: 'f16', count: 1, data: new Uint8Array(c.buffer) });
  if (withRef) {
    parts.push({ name: 'ref_vertices', dtype: 'f32', count: 9, data: new Uint8Array(v.buffer) });
    parts.push({ name: 'ref_current', dtype: 'f16', count: 1, data: new Uint8Array(c.buffer) });
    parts.push({ name: 'diff_current', dtype: 'f16', count: 1, data: new Uint8Array(c.buffer) });
  }
  let off = head;
  const arrays = parts.map((p) => {
    const a = { name: p.name, dtype: p.dtype, count: p.count, offset: off };
    off += p.data.length;
    return a;
  });
  const js = new TextEncoder().encode(JSON.stringify({ ...meta, arrays }).padEnd(head - 8, ' '));
  const buf = new Uint8Array(off);
  buf.set([82, 75, 65, 68]);
  new DataView(buf.buffer).setUint32(4, js.length, true);
  buf.set(js, 8);
  parts.forEach((p, i) => buf.set(p.data, arrays[i].offset));
  return buf.buffer;
}

function meshBin(): ArrayBuffer {
  const b = new ArrayBuffer(8 + 36 + 12);
  const dv = new DataView(b);
  dv.setUint32(0, 3, true);
  dv.setUint32(4, 1, true);
  new Float32Array(b, 8, 9).set([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  new Uint32Array(b, 44, 3).set([0, 1, 2]);
  return b;
}

afterEach(() => setTransport(null));

const VAL = [
  { design: 'd000003', file: 'a.h5', split: 'val', stored_split: 'train', params: { sweep_deg: 4, span_scale: 0.05 }, frequencies_hz: [2.01e9, 2.52e9] },
  { design: 'd000007', file: 'a.h5', split: 'val', stored_split: 'val', params: { sweep_deg: -6, span_scale: -0.1 }, frequencies_hz: [1.99e9, 2.49e9] },
];
let valUrls: string[] = [];

/** Calibration state of the fake server; `calibrate` sets a job that finishes on the second status request. */
interface FakeConfidence {
  status: 'ok' | 'none' | 'stale';
  nVal: number;
  outside?: string[];
  fails?: string;
  job?: { status: string; done: number; total: number; error: string | null } | null;
}

function fakeConfidence(s: FakeConfidence, url: string, body: Record<string, unknown>): Response {
  if (url === '/api/demo/confidence/calibrate') {
    s.job = { status: 'running', done: 0, total: 20, error: null };
    return new Response(JSON.stringify(s.job), { status: 202 });
  }
  if (url === '/api/demo/confidence') {
    const confidence = {
      score: 0.84, tol_db: 3, level: 'high', outside: s.outside ?? [], prob_within: [[1, 0.12], [2, 0.6], [3, 0.84], [5, 0.95]], band_level: 0.9,
      phi_deg: [0, 90, 180], band_db: [1, 2, 3], rms_bound_db: 3.42, current: { phi_deg: body.phi_deg, rel_err_bound: 0.38 }, n_designs: 20,
    };
    return new Response(JSON.stringify({ family: 'fam1', params: body.params, frequency_hz: body.frequency_hz, phi_deg: body.phi_deg, pol: body.pol, status: s.status, confidence: s.status === 'ok' ? confidence : null }));
  }
  const job = s.job ?? null;
  const info = s.status === 'ok' ? { n_designs: 20, spread: { kind: 'members', n: 3 }, cross_check: { level: 0.9, coverage_point: 0.914 } } : null;
  const res = new Response(JSON.stringify({ status: s.status, n_val_designs: s.nVal, min_designs: 5, info, job }));
  if (job?.status === 'running') {
    s.job = s.fails ? { ...job, status: 'failed', error: s.fails } : { ...job, status: 'done', done: 20 };
    if (!s.fails) s.status = 'ok';
  }
  return res;
}

function renderPage(fam: DemoFamily, opts: { predictFails?: boolean; conf?: FakeConfidence; diff?: (body: Record<string, unknown>) => Record<string, unknown> } = {}) {
  valUrls = [];
  const bodies: { url: string; body: Record<string, unknown> }[] = [];
  const fetch = vi.fn(async (url: string, init?: RequestInit) => {
    const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
    bodies.push({ url, body });
    const meta = { family: 'fam1', params: body.params ?? {}, n_vertices: 3, n_triangles: 1, timings: { morph_ms: 1, total_ms: 5 } };
    if (url === '/api/demo/families') return new Response(JSON.stringify({ families: [fam], n_models: fam.models.length, device: 'cpu' }));
    if (url.endsWith('/mesh.bin')) return new Response(meshBin());
    if (url === '/api/demo/warmup') return new Response(JSON.stringify({ family: 'fam1', model: null }));
    if (url === '/api/demo/morph') return new Response(payload(meta, false));
    if (url.startsWith('/api/demo/families/fam1/val')) {
      valUrls.push(url);
      return new Response(JSON.stringify({ family: 'fam1', model: '/m/run', val_fraction: 0.1, val_splits: ['val'], source: 'run', examples: VAL }));
    }
    if (url === '/api/demo/benchmark') {
      const m = { features_ms: 40, encode_ms: 300, head_ms: 600, gpu_ms: 880, solve_ms: 950 };
      return new Response(
        JSON.stringify({ family: 'fam1', model: '/m/run', device: 'cuda', device_name: 'NVIDIA A100-SXM4-80GB', frequency_hz: 2e9,
          n_rwg: 66474, n_exc: 362, repeats: 3, runs: [m, m, m], median: m, per_exc_ms: 2.624 }),
      );
    }
    if (opts.conf && url.includes('/confidence')) return fakeConfidence(opts.conf, url, body);
    if (url === '/api/demo/predict') {
      if (opts.predictFails) return new Response(JSON.stringify({ detail: 'model patladı' }), { status: 422 });
      const current = { max: 2, min: 0, unit: 'A/m', theta_deg: 90, phi_deg: body.phi_deg, pol: body.pol };
      const rcs = body.want_rcs ? { phi_deg: [0, 90, 180], co_dbsm: [1, 2, 3], cross_dbsm: [0, 0, 0] } : null;
      const model = { path: 'm', name: 'm', device: 'cpu' };
      if (body.reference === true && opts.diff) {
        const reference = {
          design: 'd000003', file: 'a.h5', split: 'val', params: { sweep_deg: 0, span_scale: 0 }, distance: 0, frequency_hz: 2e9, rcs: null,
          current: { max: 2, min: 0, unit: 'A/m', theta_deg: 90, phi_deg: 90, pol: body.pol },
        };
        return new Response(payload({ ...meta, phi_deg: body.phi_deg, pol: body.pol, current, rcs, model, reference, diff: opts.diff(body) }, true, true));
      }
      return new Response(payload({ ...meta, frequency_hz: body.frequency_hz, phi_deg: body.phi_deg, pol: body.pol, current, rcs, model }, true));
    }
    return new Response('{}', { status: 404 });
  });
  setTransport({ fetch, createSocket: () => { throw new Error('x'); } });
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <DemoPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return bodies;
}

describe('DemoPage', () => {
  it('runs the fair cold benchmark of the shown geometry and frequency', async () => {
    const bodies = renderPage(family([{ path: '/m/run', name: 'run', match: 'exact', loaded: false, val_loss: 0.02 }]));
    fireEvent.click(await screen.findByTestId('demo-bench'));
    const res = await screen.findByTestId('demo-bench-result');
    expect(res).toHaveTextContent('NVIDIA A100-SXM4-80GB · N = 66474 RWG · 362 uyarım');
    expect(res).toHaveTextContent('Toplam (öznitelik → σ): 950 ms');
    expect(res).toHaveTextContent('Yalnızca GPU: 880 ms');
    const b = bodies.find((x) => x.url === '/api/demo/benchmark')!.body;
    expect(b.model).toBe('/m/run');
    expect(b.frequency_hz).toBe(2e9);
  });

  it('without a model shows the geometry morph only and morphs on slider moves', async () => {
    const bodies = renderPage(family([]));
    const slider = await screen.findByLabelText('Ok açısı (sweep)');
    expect(screen.getByLabelText('Kanat açıklığı')).toBeInTheDocument();
    expect(await screen.findByTestId('demo-no-model')).toHaveTextContent('eğitilmiş model bulunamadı');
    await waitFor(() => expect(screen.getByTestId('demo-viewer').dataset.nv).toBe('9'));
    fireEvent.change(slider, { target: { value: '4' } });
    await waitFor(() =>
      expect(bodies.some((b) => b.url === '/api/demo/morph' && (b.body.params as Record<string, number>).sweep_deg === 4)).toBe(true),
    );
    expect(screen.getByText('+4.0°')).toBeInTheDocument();
    expect(bodies.some((b) => b.url === '/api/demo/predict')).toBe(false);
    fireEvent.click(screen.getByTestId('demo-reset'));
    expect(screen.getAllByText('±0.0°').length).toBeGreaterThan(0);
  });

  it('predicts the current (and the σ cut separately) with the first compatible model', async () => {
    const bodies = renderPage(family([{ path: '/m/run', name: 'run', match: 'exact', loaded: false, val_loss: 0.02 }]));
    await waitFor(() => expect(screen.getByTestId('demo-viewer').dataset.colored).toBe('1'));
    expect(screen.getByTestId('demo-latency-predict')).toHaveTextContent(/Tahmin: [\d.]+ ms/);
    const preds = bodies.filter((b) => b.url === '/api/demo/predict').map((b) => b.body);
    expect(preds.some((b) => b.want_rcs === false && b.model === '/m/run' && b.frequency_hz === 2e9 && b.phi_deg === 30)).toBe(true);
    await waitFor(() => expect(bodies.some((b) => b.url === '/api/demo/predict' && b.body.want_rcs === true)).toBe(true));
    fireEvent.change(screen.getByTestId('demo-phi'), { target: { value: '60' } });
    await waitFor(() => expect(bodies.some((b) => b.url === '/api/demo/predict' && b.body.phi_deg === 60)).toBe(true));
    expect(screen.queryByTestId('demo-no-model')).toBeNull();
  });

  it('shows prediction errors inline and keeps the sliders usable', async () => {
    renderPage(family([{ path: '/m/run', name: 'run', match: 'exact', loaded: false }]), { predictFails: true });
    expect(await screen.findByTestId('demo-error')).toHaveTextContent('model patladı');
    expect(screen.getByLabelText('Ok açısı (sweep)')).not.toBeDisabled();
  });

  it('opens the validation examples of the model one after another (Doğrulama örneği aç)', async () => {
    const bodies = renderPage(family([{ path: '/m/run', name: 'run', match: 'exact', loaded: false }]));
    await waitFor(() => expect(screen.getByTestId('demo-viewer').dataset.colored).toBe('1'));
    expect(screen.queryByTestId('demo-val-prev')).toBeNull();
    fireEvent.click(screen.getByText('Doğrulama örneği aç'));
    expect(await screen.findByTestId('demo-val-index')).toHaveTextContent('val örneği 1 / 2 · d000003');
    expect(valUrls[0]).toContain('model=%2Fm%2Frun');
    expect(screen.getByTestId('demo-compare')).toBeChecked();
    // parameters and frequency of the design (grid index of the current 2 GHz -> its own 2.01 GHz), reference on
    await waitFor(() =>
      expect(
        bodies.some((b) => {
          const p = b.body.params as Record<string, number> | undefined;
          return b.url === '/api/demo/predict' && b.body.reference === true && b.body.frequency_hz === 2.01e9 && p?.sweep_deg === 4 && p?.span_scale === 0.05;
        }),
      ).toBe(true),
    );
    expect((screen.getByTestId('demo-freq') as HTMLSelectElement).value).toBe(String(2.01e9));
    fireEvent.click(screen.getByTestId('demo-val-next'));
    expect(screen.getByTestId('demo-val-index')).toHaveTextContent('val örneği 2 / 2 · d000007');
    await waitFor(() => expect(bodies.some((b) => b.url === '/api/demo/morph' && (b.body.params as Record<string, number>).sweep_deg === -6)).toBe(true));
    fireEvent.click(screen.getByTestId('demo-val-next'));
    expect(screen.getByTestId('demo-val-index')).toHaveTextContent('val örneği 1 / 2');
    fireEvent.click(screen.getByTestId('demo-val-prev'));
    expect(screen.getByTestId('demo-val-index')).toHaveTextContent('val örneği 2 / 2');
    fireEvent.click(screen.getByText('Doğrulama örneği aç'));
    expect(screen.getByTestId('demo-val-index')).toHaveTextContent('val örneği 1 / 2');
    expect(valUrls).toHaveLength(1);
  });

  it('swaps the σ cut for the current-difference map and back (Akım farkı)', async () => {
    const diff = (b: Record<string, unknown>) =>
      b.phi_deg === 90
        ? { available: true, reason: null, max: 0.5, min: 0, unit: 'A/m', rel_l2: 0.123, coef_rel_l2: 0.0871, phi_deg: 90 }
        : { available: false, reason: 'phi' };
    renderPage(family([{ path: '/m/run', name: 'run', match: 'exact', loaded: false }]), { diff });
    await waitFor(() => expect(screen.getByTestId('demo-viewer').dataset.colored).toBe('1'));
    expect(screen.getByTestId('rcs-chart-mock')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('demo-diff-open'));
    expect(screen.getByTestId('demo-compare')).toBeChecked();
    expect(screen.queryByTestId('rcs-chart-mock')).toBeNull();
    // φ = 30° but the stored solution is at 90° -> explained, one click moves φ there
    const why = await screen.findByTestId('demo-diff-unavailable');
    expect(why).toHaveTextContent('başka bir φ açısında');
    fireEvent.click(within(why).getByText('φ = 90° yap'));
    await waitFor(() => expect(screen.getByTestId('demo-diff-viewer').dataset.colored).toBe('1'));
    expect(screen.getByTestId('demo-diff-stats')).toHaveTextContent('Göreli hata (yüzey L2): %12.3');
    expect(screen.getByTestId('demo-diff-stats')).toHaveTextContent('RWG katsayı hatası (L2): %8.7');
    fireEvent.click(screen.getByText('Kendi'));
    expect(screen.getByTestId('demo-diff-viewer').dataset.colored).toBe('1');
    fireEvent.click(screen.getByTestId('demo-diff-close'));
    expect(screen.queryByTestId('demo-diff')).toBeNull();
    expect(screen.getByTestId('rcs-chart-mock')).toBeInTheDocument();
  });

  const MODEL: DemoFamily['models'] = [{ path: '/m/run', name: 'run', match: 'exact', loaded: false }];

  it('shows the calibrated confidence: score, level, error band and bounds', async () => {
    const bodies = renderPage(family(MODEL), { conf: { status: 'ok', nVal: 20 } });
    const badge = await screen.findByTestId('demo-conf-badge');
    expect(badge).toHaveTextContent('%84 · yüksek');
    expect(badge.dataset.level).toBe('high');
    expect(screen.getByTestId('demo-conf-meaning')).toHaveTextContent('RMS hatası %84 olasılıkla 3 dB’nin altında');
    expect(screen.getByTestId('demo-conf-bounds')).toHaveTextContent('Kesitin RMS hatası ≤ 3.4 dB');
    expect(screen.getByTestId('demo-conf-bounds')).toHaveTextContent('Yüzey akımı hatası (φ = 30°) ≤ %38');
    expect(screen.getByTestId('demo-conf-info')).toHaveTextContent('görülmemiş tasarımlarda açıların %91');
    expect(screen.getByTestId('rcs-chart-mock').dataset.band).toBe('%90 hata bandı: 1,2,3');
    expect(screen.getByTestId('demo-sigma-band')).toHaveTextContent('± 1.3 dB'); // interpolated at φ = 30°
    const b = bodies.find((x) => x.url === '/api/demo/confidence')!.body;
    expect(b).toMatchObject({ family: 'fam1', model: '/m/run', frequency_hz: 2e9, phi_deg: 30, pol: 'theta' });
    // a stricter tolerance: same prediction, lower score, no new request
    const n = bodies.length;
    fireEvent.click(screen.getByText('1 dB'));
    expect(badge).toHaveTextContent('%12 · düşük');
    expect(bodies.length).toBe(n);
    fireEvent.click(screen.getByTestId('demo-conf-band'));
    expect(screen.getByTestId('rcs-chart-mock').dataset.band).toBe('');
    expect(screen.queryByTestId('demo-sigma-band')).toBeNull();
  });

  it('never shows the confidence of another shape while the new one is computed', async () => {
    renderPage(family(MODEL), { conf: { status: 'ok', nVal: 20 } });
    await screen.findByTestId('demo-conf-badge');
    fireEvent.click(screen.getByText('φ (yatay)'));
    expect(screen.queryByTestId('demo-conf-badge')).toBeInTheDocument(); // still the old, matching cut
    const seen: string[] = [];
    await waitFor(() => {
      seen.push(screen.queryByTestId('demo-conf-badge') ? 'x' : '');
      expect(seen).toContain('');
    }, { interval: 1 });
    expect(await screen.findByTestId('demo-conf-badge')).toBeInTheDocument();
  });

  it('warns outside the calibrated range', async () => {
    renderPage(family(MODEL), { conf: { status: 'ok', nVal: 20, outside: ['shape'] } });
    const badge = await screen.findByTestId('demo-conf-badge');
    expect(badge).toHaveTextContent('kapsam dışı');
    expect(badge.dataset.level).toBe('outside');
    expect(screen.getByTestId('demo-conf-outside-shape')).toHaveTextContent('çözücüyle doğrulayın');
  });

  it('calibrates from the page and then shows the confidence', async () => {
    const bodies = renderPage(family(MODEL), { conf: { status: 'none', nVal: 20 } });
    expect(await screen.findByTestId('demo-conf-missing')).toHaveTextContent('henüz ölçülmedi');
    expect(screen.queryByTestId('demo-conf-badge')).toBeNull();
    expect(bodies.some((b) => b.url === '/api/demo/confidence')).toBe(false);
    fireEvent.click(screen.getByTestId('demo-conf-calibrate'));
    expect(await screen.findByTestId('demo-conf-progress')).toHaveTextContent('kalibrasyon 0 / 20');
    expect(bodies.find((b) => b.url === '/api/demo/confidence/calibrate')!.body).toEqual({ family: 'fam1', model: '/m/run' });
    expect(await screen.findByTestId('demo-conf-badge', {}, { timeout: 3000 })).toHaveTextContent('%84');
    expect(screen.getByTestId('demo-conf-calibrate')).toHaveTextContent('Yeniden kalibre et');
  });

  it('explains a stale calibration, too few designs and a failed calibration', async () => {
    renderPage(family(MODEL), { conf: { status: 'stale', nVal: 3 } });
    const m = await screen.findByTestId('demo-conf-missing');
    expect(m).toHaveTextContent('ağırlıkları kalibrasyondan sonra değişti');
    expect(m).toHaveTextContent('En az 5 doğrulama tasarımı gerekir (bulunan: 3)');
    expect(screen.getByTestId('demo-conf-calibrate')).toBeDisabled();
    cleanup();
    renderPage(family(MODEL), { conf: { status: 'none', nVal: 9, fails: 'Kalibrasyon yapılamadı: x' } });
    fireEvent.click(await screen.findByTestId('demo-conf-calibrate'));
    expect(await screen.findByTestId('demo-conf-failed', {}, { timeout: 3000 })).toHaveTextContent('Kalibrasyon yapılamadı: x');
    expect(screen.getByTestId('demo-conf-calibrate')).not.toBeDisabled();
  });

  it('explains when no family is available', async () => {
    const fetch = vi.fn(async () => new Response(JSON.stringify({ families: [], n_models: 0, device: 'cpu' })));
    setTransport({ fetch, createSocket: () => { throw new Error('x'); } });
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <DemoPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(await screen.findByTestId('demo-no-families')).toHaveTextContent('RKA_DATASET_DIRS');
  });
});
