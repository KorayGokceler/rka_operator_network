/** Data library: folders of data sets and the Google Drive connection (backend/app/routers/library.py). */
import { useQuery } from '@tanstack/react-query';
import { requestJson } from './client';

export interface LibraryFolder {
  path: string;
  exists: boolean;
  removable: boolean;
  /** the application's own folder (downloads, data sets made here) */
  own: boolean;
  n_files: number;
  size_bytes: number;
}

export interface DriveDownload {
  id: string;
  name: string;
  size_bytes: number;
  done_bytes: number;
  bytes_per_s: number | null;
  state: 'queued' | 'running' | 'done' | 'failed' | 'stopped';
  error: string | null;
  path: string | null;
}

export interface LibraryView {
  folders: LibraryFolder[];
  drive: {
    configured: boolean;
    same_computer: boolean;
    sign_in: 'waiting' | 'done' | 'failed' | null;
    error: string | null;
    folder: string;
    downloads: DriveDownload[];
  };
}

export interface BrowseView {
  path: string;
  parent: string | null;
  places: string[];
  folders: string[];
  files: { name: string; size_bytes: number }[];
}

const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const addFolder = (path: string) => requestJson<LibraryView>('/library/folders', json({ path }));
export const removeFolder = (path: string) => requestJson<LibraryView>('/library/folders/remove', json({ path }));
export const setDriveClient = (text: string) => requestJson<LibraryView>('/library/drive/client', json({ text }));
export const connectDrive = () => requestJson<{ url: string }>('/library/drive/connect', { method: 'POST' });
export const cancelDrive = () => requestJson<LibraryView>('/library/drive/cancel', { method: 'POST' });

export const driveBusy = (d: LibraryView['drive'] | undefined) => !!d && (d.sign_in === 'waiting' || d.downloads.some((x) => x.state === 'queued' || x.state === 'running'));

export const useLibrary = () =>
  useQuery({
    queryKey: ['library'],
    queryFn: () => requestJson<LibraryView>('/library'),
    refetchInterval: (q) => (driveBusy(q.state.data?.drive) ? 1000 : false),
    meta: { silent: true },
  });

export const useBrowse = (path: string | null, enabled: boolean) =>
  useQuery({
    queryKey: ['library', 'browse', path],
    queryFn: () => requestJson<BrowseView>('/library/browse', undefined, path ? { path } : undefined),
    enabled,
    retry: 0,
    meta: { silent: true },
  });
