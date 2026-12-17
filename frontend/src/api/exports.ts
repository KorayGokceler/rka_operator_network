import { requestJson } from './client';

export interface SavedExport {
  path: string;
  name: string;
  dir: string;
  bytes: number;
}

/** Writes a PNG into the backend's export folder (Colab: Drive MyDrive/rka/exports). */
export function savePng(png: Blob, name: string): Promise<SavedExport> {
  return requestJson<SavedExport>('/exports/png', { method: 'POST', headers: { 'Content-Type': 'image/png' }, body: png }, { name });
}
