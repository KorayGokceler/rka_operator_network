import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { setTransport } from '../api/client';
import OptimizePage from './OptimizePage';

vi.mock('./demo/DemoScene', () => ({ DemoScene: () => <div data-testid="shape" /> }));
vi.mock('../charts/PlotlyChart', async (orig) => ({ ...(await orig<object>()), PlotlyChart: (p: { testId?: string; data: { name?: string }[] }) => <div data-testid={p.testId}>{p.data.map((d) => d.name).join('|')}</div> }));

const FAM = {
  id: 'f1', kind: 'remesh', name: 'İHA', family: 'uav', profile: 'u', files: [], n_designs: 2, n_unknowns: 10, n_triangles: 0,
  params: [{ name: 'span', group: 'wing', lo: 1, hi: 2, default: 1.5, unit: 'm', description: '', display_scale: 1 }],
  frequencies_hz: [9.65e9], phi_deg: [0, 90, 180], theta_deg: [85], polarizations: ['theta', 'phi'], base_mesh: null, base_ready: true,
  models: [{ path: '/m/a', name: 'modelim', match: 'exact', loaded: false }], other_models: [],
};
const D = (n: number, v: number) => ({ n, generation: 0, params: { span: 1.2 }, value_dbsm: v, score: v, volume: 1, coverage: 0.5, curves: [[[v, v, v]]] });

function run(body: Record<string, unknown>, verifications: unknown[] = []) {
  return {
    id: 'r1', name: '', created_at: '2026-12-30T10:00:00Z', state: 'done', reason: 'converged', error: null, stage: null, request: body, family_name: 'İHA',
    generation: 3, evaluated: 14, rejected: 0, total: 14, seconds: 1, seconds_left: null, phi_deg: [0, 90, 180], base: D(0, -10), best: D(5, -14),
    top: [D(5, -14), D(3, -13)], history: [], points: [[3, -13, 0], [5, -14, 1]], verifications,
  };
}

function page(families: unknown[], at = '/optimizasyon') {
  const posts: { url: string; body: Record<string, unknown> }[] = [];
  let current: Record<string, unknown> | null = null;
  const js = (x: unknown, status = 200) => new Response(JSON.stringify(x), { status });
  setTransport({
    fetch: async (url, init) => {
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (init?.method === 'POST') posts.push({ url, body });
      if (url === '/api/demo/families') return js({ families, n_models: 1, device: 'cpu' });
      if (url === '/api/optimize/runs' && init?.method === 'POST') return js((current = run(body)));
      if (url === '/api/optimize/runs') return js({ runs: current ? [current] : [] });
      if (url === '/api/optimize/runs/r1/verify')
        return js((current = run(current!.request as Record<string, unknown>, [0, 5].map((n) => ({ n, geometry_id: 'g', jobs: ['j'], model_dbsm: n ? -14 : -10, state: 'completed', fraction: 1, error: null, solver_dbsm: n ? -13 : -10.5, curves: [[[-13, -13, -13]]] })))));
      if (url === '/api/optimize/runs/r1') return js(current);
      return js({ detail: 'yok' }, 404);
    },
    createSocket: () => { throw new Error('x'); },
  });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[at]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Routes>
          <Route path="/optimizasyon" element={<OptimizePage />} />
          <Route path="/optimizasyon/:id" element={<OptimizePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return posts;
}

afterEach(cleanup);

describe('OptimizePage', () => {
  it('sets up, runs and checks a search', async () => {
    const posts = page([FAM]);
    expect(await screen.findByText('İlk aramanızı başlatın')).toBeInTheDocument();
    // a bound in the units of the page (mm) becomes metres in the request
    fireEvent.change(screen.getByLabelText('Kanat açıklığı en az'), { target: { value: '1200' } });
    fireEvent.click(screen.getByTestId('opt-start'));
    await screen.findByTestId('opt-designs');
    expect(posts[0].body).toMatchObject({ family: 'f1', model: '/m/a', variables: [{ name: 'span', lo: 1.2, hi: 2 }], goal: 'min', statistic: 'mean' });
    expect(screen.getByTestId('opt-state')).toHaveTextContent('Tamamlandı · artık iyileşmiyor');
    expect(screen.getByTestId('opt-best')).toHaveTextContent('−14.0');
    expect(screen.getByTestId('opt-solver-gain')).toHaveTextContent('çözücüyle doğrulanmadı');

    fireEvent.click(screen.getByTestId('opt-verify'));
    await waitFor(() => expect(screen.getByTestId('opt-solver-gain')).toHaveTextContent('−2.5'));
    expect(posts.at(-1)).toMatchObject({ url: '/api/optimize/runs/r1/verify', body: { designs: [0, 5, 3] } });
    expect(within(screen.getByTestId('opt-designs')).getAllByText(/model farkı/)).toHaveLength(2);
    expect(screen.getByTestId('opt-curve')).toHaveTextContent('Başlangıç|Başlangıç (çözücü)|Tasarım 5 (model)|Tasarım 5 (çözücü)');
  });

  it('shows a verdict and never calls an unsolved design checked', async () => {
    const body = { goal: 'min', variables: [{ name: 'span', lo: 1.2, hi: 2 }], frequencies_hz: [1e9], polarizations: ['theta'], phi_from: 0, phi_to: 0, limit_db: 1 };
    const wrong = { n: 5, geometry_id: 'g', jobs: ['j'], model_dbsm: -14, state: 'completed', fraction: 1, error: null, solver_dbsm: -9, curves: [[[-9]]], difference_db: -5, limit_db: 1, limit_source: 'request', agrees: false };
    setTransport({
      fetch: async (url) => {
        const js = (x: unknown) => new Response(JSON.stringify(x), { status: 200 });
        if (url === '/api/demo/families') return js({ families: [FAM], n_models: 1, device: 'cpu' });
        if (url === '/api/optimize/runs/r1') return js(run(body, [wrong]));
        return js({ runs: [] });
      },
      createSocket: () => { throw new Error('x'); },
    });
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={['/optimizasyon/r1']} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <Routes>
            <Route path="/optimizasyon/:id" element={<OptimizePage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(await screen.findByTestId('opt-disagree')).toHaveTextContent('kabul sınırı 1');
    expect(screen.getByTestId('opt-verdict')).toHaveTextContent('uyuşmuyor');
    expect(screen.getByTestId('opt-best-solved')).toHaveTextContent('Tasarım 5');
    expect(screen.getByTestId('model-note')).toHaveTextContent('Doğruluğu ölçülmedi');
  });

  it('blocks the start and says why', async () => {
    page([{ ...FAM, models: [] }]);
    expect(await screen.findByText('Bir model gerekli')).toBeInTheDocument();
    expect(screen.getByTestId('opt-start')).toBeDisabled();
  });

  it('tells what is missing without a parametric data set', async () => {
    page([]);
    expect(await screen.findByText(/parametrik bir veri seti/)).toBeInTheDocument();
  });
});
