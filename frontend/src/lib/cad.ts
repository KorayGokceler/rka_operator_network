import type { CadReport } from '../api/types';
import { bt, getT } from '../i18n';

export const CAD_EXTENSIONS = ['.step', '.stp', '.iges', '.igs'] as const;
export const MESH_EXTENSIONS = ['.msh', '.stl', '.obj'] as const;

/** True for STEP / IGES file names (case-insensitive). */
export function isCadFile(name: string | undefined | null): boolean {
  return /\.(step|stp|iges|igs)$/i.test(name ?? '');
}

/** Value of the file input's `accept` attribute. */
export const UPLOAD_ACCEPT = [...MESH_EXTENSIONS, ...CAD_EXTENSIONS].join(',');

/**
 * Warnings to show for a CAD report: the backend's (Turkish) warnings translated, with a guaranteed
 * "not closed" notice when the surface is open and the backend did not send one.
 */
export function cadWarnings(r: CadReport): string[] {
  const w = [...(r.warnings ?? [])];
  if (!r.closed && !w.some((x) => /kapalı değil/i.test(x))) {
    w.push(getT().geometry.cad.notClosed(r.remaining_boundary_edges));
  }
  return w.map((x) => bt(x));
}

/** Total perimeter of the holes the importer filled (m). */
export function filledPerimeter(r: CadReport): number {
  return (r.filled_holes ?? []).reduce((a, h) => a + h.perimeter_m, 0);
}
