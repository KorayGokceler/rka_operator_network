import type { Geometry, GeometryProgress, GeometryStatus } from '../api/types';

/** Status of a geometry; backends without async processing never send it (= ready). */
export function geometryStatus(g: Pick<Geometry, 'status'> | null | undefined): GeometryStatus {
  return g?.status ?? 'ready';
}

export const isProcessing = (g: Pick<Geometry, 'status'> | null | undefined) => geometryStatus(g) === 'processing';
export const isReady = (g: Pick<Geometry, 'status'> | null | undefined) => geometryStatus(g) === 'ready';
export const isFailed = (g: Pick<Geometry, 'status'> | null | undefined) => geometryStatus(g) === 'failed';

/** True for CAD uploads and generated shapes: they can be re-meshed without re-uploading. */
export function canRemesh(g: Pick<Geometry, 'source' | 'filename' | 'shape' | 'cad_report'>): boolean {
  if (g.source === 'generated') return !!g.shape;
  return !!g.cad_report || /\.(step|stp|iges|igs)$/i.test(g.filename ?? '');
}

const STAGE_LABELS: Record<string, string> = {
  queued: 'Sırada bekliyor',
  import: 'CAD okunuyor',
  heal: 'Onarım',
  mesh: 'Ağ üretiliyor',
  repair: 'Ağ onarılıyor',
  stats: 'İstatistikler',
  done: 'Hazır',
  failed: 'Başarısız',
};

/** Short Turkish stage text, e.g. "Onarım 2/6". */
export function stageText(p: GeometryProgress | null | undefined): string {
  if (!p) return STAGE_LABELS.queued;
  const base = STAGE_LABELS[p.stage] ?? p.stage;
  if (p.stage === 'heal' && p.attempt && p.n_attempts) return `${base} ${p.attempt}/${p.n_attempts}`;
  return base;
}

/** Overall progress in [0, 1] (0 when unknown). */
export function progressFraction(p: GeometryProgress | null | undefined): number {
  const f = p?.fraction ?? 0;
  return Math.min(1, Math.max(0, Number.isFinite(f) ? f : 0));
}

/** Poll interval (ms) of the geometry list while something is processing; false when idle. */
export function geometryPollInterval(list: Geometry[] | undefined): number | false {
  return list?.some(isProcessing) ? 1000 : false;
}
