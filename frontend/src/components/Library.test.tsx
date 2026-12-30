import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { setTransport } from '../api/client';
import { LibrarySources } from './Library';

function show(drive: Record<string, unknown> = {}) {
  const calls: { url: string; body: unknown }[] = [];
  let folders = [{ path: '/app/data/datasets', exists: true, removable: false, own: true, n_files: 0, size_bytes: 0 }];
  const view = () => ({ folders, drive: { configured: true, same_computer: true, sign_in: null, error: null, folder: '/d', downloads: [], ...drive } });
  setTransport({
    fetch: async (url, init) => {
      const js = (x: unknown) => new Response(JSON.stringify(x));
      if (init?.method === 'POST') calls.push({ url, body: init.body ? JSON.parse(String(init.body)) : null });
      if (url.startsWith('/api/library/browse')) {
        const p = new URL(url, 'http://x').searchParams.get('path') ?? '/home/a';
        return js({ path: p, parent: '/home', places: ['/home/a'], folders: p === '/home/a' ? ['veri'] : [], files: p === '/home/a' ? [] : [{ name: 'uav.h5', size_bytes: 4e10 }] });
      }
      if (url === '/api/library/folders') folders = [...folders, { path: '/home/a/veri', exists: true, removable: true, own: false, n_files: 1, size_bytes: 4e10 }];
      if (url === '/api/library/drive/connect') return js({ url: 'https://accounts.google.com/x' });
      return js(view());
    },
    createSocket: () => { throw new Error('x'); },
  });
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><LibrarySources /></QueryClientProvider>);
  return calls;
}

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe('data library', () => {
  it('adds a folder chosen in the browser', async () => {
    const calls = show();
    fireEvent.click(await screen.findByTestId('library-add'));
    fireEvent.click(await screen.findByText('veri'));
    expect(await screen.findByText(/uav\.h5/)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('library-pick'));
    await waitFor(() => expect(screen.getAllByTestId('library-folder')).toHaveLength(2));
    expect(calls).toEqual([{ url: '/api/library/folders', body: { path: '/home/a/veri' } }]);
    expect(screen.queryByTestId('library-picker')).toBeNull();
  });

  it('opens the page of Google in a window of its own', async () => {
    const win = { opener: {}, location: { href: '' }, close: vi.fn() };
    vi.spyOn(window, 'open').mockReturnValue(win as unknown as Window);
    show();
    await waitFor(() => expect(screen.getByTestId('library-drive')).toBeEnabled());
    fireEvent.click(screen.getByTestId('library-drive'));
    await waitFor(() => expect(win.location.href).toBe('https://accounts.google.com/x'));
    expect(win.opener).toBeNull();
  });

  it('explains the set-up when the installation has no Google client, and shows downloads', async () => {
    show({ configured: false, downloads: [{ id: 'x', name: 'a.h5', size_bytes: 100, done_bytes: 50, bytes_per_s: null, state: 'failed', error: 'Dosya seçilmedi', path: null }] });
    await waitFor(() => expect(screen.getByTestId('library-drive')).toBeEnabled());
    fireEvent.click(screen.getByTestId('library-drive'));
    expect(screen.getByTestId('library-drive-setup')).toHaveTextContent('istemci dosyasını');
    expect(screen.getByTestId('library-download')).toHaveTextContent('Dosya seçilmedi');
  });
});
