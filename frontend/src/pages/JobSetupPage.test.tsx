import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { setTransport } from '../api/client';
import type { Geometry } from '../api/types';
import JobSetupPage from './JobSetupPage';

vi.mock('../three/SetupPreview', () => ({ SetupPreview: () => null, PreviewLegend: () => null }));

const base: Geometry = {
  id: 'g_ok', name: 'küre', source: 'generated', created_at: '2026-01-02T00:00:00Z', n_vertices: 5, n_triangles: 6, n_edges: 9,
  closed: true, bbox_min: [-1, -1, -1], bbox_max: [1, 1, 1], max_edge_m: 0.1, mean_edge_m: 0.1, params: {}, status: 'ready',
};
const list: Geometry[] = [
  { ...base, id: 'g_busy', name: 'CAD işleniyor', created_at: '2026-01-03T00:00:00Z', status: 'processing', n_triangles: 0,
    progress: { stage: 'heal', message: '', fraction: 0.3, attempt: 1, n_attempts: 6 } },
  { ...base, id: 'g_bad', name: 'CAD hatalı', created_at: '2026-01-02T12:00:00Z', status: 'failed', error: 'x', n_triangles: 0 },
  base,
];

afterEach(() => setTransport(null));

function renderPage() {
  const fetch = vi.fn(async (url: string) => {
    if (url.startsWith('/api/geometries/g_ok/mesh')) return new Response('nope', { status: 404 });
    if (url.includes('/estimate')) return new Response('{}', { status: 422 });
    return new Response(JSON.stringify(list), { headers: { 'Content-Type': 'application/json' } });
  });
  setTransport({ fetch, createSocket: () => { throw new Error('x'); } });
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <JobSetupPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return fetch;
}

describe('JobSetupPage geometry selection', () => {
  it('disables geometries that are processing or failed and selects a ready one', async () => {
    const fetch = renderPage();
    const select = (await screen.findByLabelText('Geometri')) as HTMLSelectElement;
    await waitFor(() => expect(select.value).toBe('g_ok'));
    const opts = Object.fromEntries([...select.options].map((o) => [o.value, o]));
    expect(opts.g_ok.disabled).toBe(false);
    expect(opts.g_busy.disabled).toBe(true);
    expect(opts.g_busy.textContent).toContain('İşleniyor');
    expect(opts.g_busy.title).toMatch(/seçilemez/);
    expect(opts.g_bad.disabled).toBe(true);
    expect(opts.g_bad.textContent).toContain('Başarısız');
    // never fetches the mesh / estimate of a geometry that is not ready
    const urls = fetch.mock.calls.map((c) => c[0]);
    expect(urls.some((u) => u.includes('g_busy') || u.includes('g_bad'))).toBe(false);
    expect(screen.queryByTestId('geometry-not-ready')).toBeNull();
  });
});
