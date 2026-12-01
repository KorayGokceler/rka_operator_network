import type { Geometry, Job } from '../../api/types';

export interface TabProps {
  job: Job;
  geometry: Geometry | undefined;
}

export function sphereRadiusFromGeometry(g: Geometry | undefined): number | undefined {
  const shape = g?.shape ?? g?.params?.shape;
  if (!g || shape !== 'sphere') return undefined;
  const r = Number(g.params.radius);
  if (Number.isFinite(r) && r > 0) return r;
  return (g.bbox_max[0] - g.bbox_min[0]) / 2;
}
