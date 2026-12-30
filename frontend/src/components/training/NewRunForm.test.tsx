import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { setTransport } from '../../api/client';
import type { TrainingOptions } from '../../api/training';
import { NewRunForm } from './NewRunForm';

const options = {
  presets: [
    { id: 'onerilen', label: 'Önerilen', variants: [], description: '' },
    { id: 'hizli', label: 'Hızlı deneme', variants: [], description: '' },
    { id: 'sunum', label: 'PRIME', variants: ['a'], description: '', hidden: true },
  ],
  hardware: { gpus: [{ index: 0, name: 'L40S', memory_total_bytes: 5e10, memory_free_bytes: 5e10, bf16: true }], cpu_count: 8, default_device: 'gpu', ram_total_bytes: 1e11, ram_available_bytes: 1e11, cache_dir: '/c', cache_free_bytes: 1e12 },
  files: [{ path: '/d/uav.h5', name: 'uav.h5', root: '/d', folder: '', n_designs: 224, size_bytes: 4e10, splits: { train: 192, val: 32 }, frequencies_hz: [9.65e9] }],
  catalog: { scanning: false, scanned_at: 1 },
  warnings: [],
  section_titles: {},
  config_files: [],
  dataset_roots: ['/d'],
  model_root: '/m',
  model_root_listed: true,
  max_active: 1,
} as unknown as TrainingOptions;

function show() {
  const posts: { url: string; body: Record<string, unknown> }[] = [];
  const tuned = (method: string) => ({ values: { 'train.max_steps': method === 'probe' ? 7200 : 100 }, reasons: {}, notes: [], runtime: { threads: 4 }, method, estimate: {}, probe: null });
  setTransport({
    fetch: async (url, init) => {
      const js = (x: unknown) => new Response(JSON.stringify(x));
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      if (init?.method === 'POST') posts.push({ url, body });
      if (url.startsWith('/api/training/config')) return js({ preset: 'onerilen', variant: null, device: 'gpu', base_file: 'x', config: {}, flat: { 'train.max_steps': 100, 'data.batch_size': 1, 'train.lr': 1e-3 }, schema: [], section_titles: {} });
      if (url === '/api/training/staging') return js({ needed: false, ok: true, files: [], bytes_to_copy: 0, bytes_total: 0, free_bytes: 1, message: null });
      if (url === '/api/training/model-size') return js({ n_params: 1.5e6, weights_bytes: 6e6, train_state_bytes: null, error: null });
      if (url === '/api/training/autotune') return js(body.probe ? { status: 'running', probe_id: 'p1' } : { status: 'done', tuned: tuned('analytic') });
      if (url === '/api/training/autotune/p1') return js({ id: 'p1', status: 'done', progress: [], fraction: 1, message: '', result: null, error: null, tuned: tuned('probe') });
      if (url === '/api/training/runs') return js({ id: 'run-1' });
      throw new Error(url);
    },
    createSocket: () => { throw new Error('x'); },
  });
  const started: string[] = [];
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><NewRunForm options={options} copyFrom={null} onStarted={(id) => started.push(id)} /></QueryClientProvider>);
  return { posts, started };
}

afterEach(cleanup);

describe('new training run', () => {
  it('shows only what is needed and keeps the technical settings closed', async () => {
    show();
    expect(await screen.findByText('Önerilen')).toBeInTheDocument();
    expect(screen.queryByText('PRIME')).toBeNull();
    expect(screen.queryByTestId('hardware-panel')).toBeNull();
    fireEvent.click(screen.getByTestId('advanced'));
    expect(screen.getByTestId('hardware-panel')).toBeInTheDocument();
  });

  it('measures the speed first when a time is set, then starts by itself', async () => {
    const { posts, started } = show();
    fireEvent.click((await screen.findAllByRole('checkbox'))[0]);
    await waitFor(() => expect(screen.getByTestId('start-run')).toBeEnabled());
    fireEvent.click(screen.getByTestId('start-run'));
    await waitFor(() => expect(started).toEqual(['run-1']), { timeout: 5000 });
    const run = posts.filter((p) => p.url === '/api/training/runs');
    expect(run).toHaveLength(1);
    expect((run[0].body.config as { train: { max_steps: number } }).train.max_steps).toBe(7200);
  });
});
