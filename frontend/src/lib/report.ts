/** PDF reports of the server (/api/reports, backend/app/report.py). */
import type { Lang } from '../i18n';
import { translateBackend } from '../i18n/backend';
import { downloadBlob } from './format';
import { requestBlob } from '../api/client';

export interface ReportOptions {
  lang: Lang;
  organisation: string;
  /** JPEG, base64 */
  logo: string | null;
  geometry: boolean;
}

export type ReportTarget =
  | { kind: 'jobs'; jobs: string[] }
  /** `labels`: names of the parameters in the chosen language (the server only knows the keys) */
  | { kind: 'search'; id: string; familyName: string; labels: (lang: Lang) => Record<string, string> };

/** Most jobs that can stand side by side in a report. */
export const MAX_COMPARED = 4;

export function reportRequest(target: ReportTarget, o: ReportOptions): { path: string; body: Record<string, unknown> } {
  const common = { lang: o.lang, organisation: o.organisation.trim(), logo: o.logo, geometry: o.geometry };
  if (target.kind === 'jobs') return { path: '/reports/jobs', body: { jobs: target.jobs, ...common } };
  const family = o.lang === 'tr' ? target.familyName : translateBackend(target.familyName);
  return {
    path: `/reports/optimizations/${encodeURIComponent(target.id)}`,
    body: { ...common, labels: { ...target.labels(o.lang), [target.familyName]: family } },
  };
}

export async function downloadReport(target: ReportTarget, o: ReportOptions): Promise<void> {
  const { path, body } = reportRequest(target, o);
  const name = target.kind === 'search' ? target.id : target.jobs.length > 1 ? 'karsilastirma' : target.jobs[0];
  downloadBlob(await requestBlob(path, body), `crest-studio-rapor-${name}.pdf`);
}

/** Any picture the browser can show as a JPEG on white, small enough for the head of a page. */
export async function logoJpeg(file: File): Promise<string> {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error(file.name));
      img.src = url;
    });
    const k = Math.min(1, 1000 / (img.naturalWidth || 1000), 400 / (img.naturalHeight || 400));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round((img.naturalWidth || 1000) * k));
    canvas.height = Math.max(1, Math.round((img.naturalHeight || 400) * k));
    const g = canvas.getContext('2d');
    if (!g) throw new Error(file.name);
    g.fillStyle = '#ffffff';
    g.fillRect(0, 0, canvas.width, canvas.height);
    g.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.93).split(',')[1];
  } finally {
    URL.revokeObjectURL(url);
  }
}
