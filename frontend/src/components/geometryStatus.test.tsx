import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import { setTransport, type Transport } from '../api/client';
import { useGeometries } from '../api/hooks';
import type { Geometry } from '../api/types';
import { GeometryNotReady, GeometryProgressInfo, GeometryStatusBadge, RemeshForm } from './GeometryStatus';
import { UploadGeometryForm } from './GeometryForms';

const READY: Geometry = {
  id: 'g_1', name: 'duct', source: 'uploaded', created_at: '2026-01-01T00:00:00Z', n_vertices: 10, n_triangles: 12, n_edges: 18,
  closed: true, bbox_min: [0, 0, 0], bbox_max: [1, 1, 1], max_edge_m: 0.1, mean_edge_m: 0.08, params: {},
  filename: 'duct.igs', edge_length_m: 0.00586, status: 'ready', progress: null, error: null,
  cad_report: { format: 'IGES' } as Geometry['cad_report'],
};
const PROCESSING: Geometry = {
  ...READY, status: 'processing', n_triangles: 0,
  progress: { stage: 'heal', message: 'Onarım denemesi 2/6', fraction: 0.35, attempt: 2, n_attempts: 6 },
};
const FAILED: Geometry = { ...READY, status: 'failed', error: 'CAD dosyasından ağ üretilemedi: boş' };

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
const transportOf = (fetch: Transport['fetch'], extra: Partial<Transport> = {}): Transport => ({
  fetch,
  createSocket: () => {
    throw new Error('no socket');
  },
  ...extra,
});

function wrapper() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return ({ children }: { children: ReactNode }) => <QueryClientProvider client={qc}>{children}</QueryClientProvider>;
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
});
afterEach(() => {
  vi.useRealTimers();
  setTransport(null);
});

describe('processing badge / progress', () => {
  it('shows İşleniyor… with stage text and a progress bar', () => {
    render(
      <>
        <GeometryStatusBadge geometry={PROCESSING} />
        <GeometryProgressInfo geometry={PROCESSING} />
      </>,
    );
    expect(screen.getByTestId('geometry-processing-badge')).toHaveTextContent('İşleniyor…');
    expect(screen.getByTestId('geometry-stage')).toHaveTextContent('Onarım 2/6');
    expect(screen.getByTestId('geometry-stage')).toHaveTextContent('35%');
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '35');
  });

  it('shows the failure reason; no badge for ready geometries', () => {
    const { container } = render(<GeometryStatusBadge geometry={READY} />);
    expect(container).toBeEmptyDOMElement();
    render(<GeometryNotReady geometry={FAILED} />);
    expect(screen.getByTestId('geometry-error')).toHaveTextContent('CAD dosyasından ağ üretilemedi');
  });
});

describe('geometry list polling', () => {
  it('polls every second while a geometry is processing and stops when it is ready', async () => {
    let calls = 0;
    const fetch = vi.fn(async () => {
      calls += 1;
      return json([calls < 3 ? PROCESSING : READY]);
    });
    setTransport(transportOf(fetch));
    const { result } = renderHook(() => useGeometries(), { wrapper: wrapper() });
    await waitFor(() => expect(result.current.data?.[0].status).toBe('processing'));
    expect(calls).toBe(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1100);
    });
    expect(calls).toBe(2);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1100);
    });
    await waitFor(() => expect(result.current.data?.[0].status).toBe('ready'));
    const done = calls;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(calls).toBe(done); // no polling once nothing is processing
  });
});

describe('RemeshForm', () => {
  const post = () => {
    const fetch = vi.fn(async (_u: string, init?: RequestInit) => json({ ...PROCESSING, request: init?.body }));
    setTransport(transportOf(fetch));
    return fetch;
  };

  it('posts edge_length_m to /remesh', async () => {
    const fetch = post();
    render(<RemeshForm geometry={READY} />, { wrapper: wrapper() });
    fireEvent.change(screen.getByLabelText('Kenar uzunluğu'), { target: { value: '0.00293' } });
    fireEvent.click(screen.getByRole('button', { name: 'Yeniden ağ ör' }));
    await waitFor(() => expect(fetch).toHaveBeenCalled());
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe('/api/geometries/g_1/remesh');
    expect(init?.method).toBe('POST');
    expect(JSON.parse(String(init?.body))).toEqual({ edge_length_m: 0.00293 });
  });

  it('posts frequency + elements per wavelength', async () => {
    const fetch = post();
    render(<RemeshForm geometry={{ ...READY, mesh_frequency_hz: 5.12e9, elements_per_wavelength: 10 }} />, { wrapper: wrapper() });
    fireEvent.change(screen.getByLabelText('Eleman / dalga boyu'), { target: { value: '12' } });
    fireEvent.click(screen.getByRole('button', { name: 'Yeniden ağ ör' }));
    await waitFor(() => expect(fetch).toHaveBeenCalled());
    expect(JSON.parse(String(fetch.mock.calls[0][1]?.body))).toEqual({ frequency_hz: 5.12e9, elements_per_wavelength: 12 });
  });

  it('is disabled while the geometry is processing', () => {
    render(<RemeshForm geometry={PROCESSING} />, { wrapper: wrapper() });
    expect(screen.getByRole('button', { name: 'Ağ üretiliyor…' })).toBeDisabled();
  });
});

describe('UploadGeometryForm', () => {
  it('reports upload progress separately and hands the processing geometry to onCreated', async () => {
    let finish: (r: Response) => void = () => undefined;
    const upload = vi.fn(
      (_u: string, form: FormData, onProgress: (l: number, t: number) => void) =>
        new Promise<Response>((resolve) => {
          const f = form.get('file') as File;
          onProgress(f.size / 2, f.size);
          finish = resolve;
        }),
    );
    setTransport(transportOf(vi.fn(async () => json([])), { upload }));
    const onCreated = vi.fn();
    render(<UploadGeometryForm onCreated={onCreated} />, { wrapper: wrapper() });
    const file = new File([new Uint8Array(2048)], 'duct.igs');
    fireEvent.change(screen.getByLabelText(/Dosya/), { target: { files: [file] } });
    fireEvent.click(screen.getByRole('button', { name: 'Yükle' }));
    await waitFor(() => expect(screen.getByTestId('upload-progress')).toHaveTextContent('50%'));
    expect(upload.mock.calls[0][0]).toBe('/api/geometries/upload');
    await act(async () => finish(json(PROCESSING)));
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(expect.objectContaining({ id: 'g_1', status: 'processing' })));
    expect(screen.queryByTestId('upload-progress')).toBeNull();
  });
});
