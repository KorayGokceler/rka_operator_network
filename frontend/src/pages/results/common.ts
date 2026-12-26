import type { ReactNode } from 'react';
import type { Geometry, Job } from '../../api/types';

export interface TabProps {
  job: Job;
  geometry: Geometry | undefined;
  /** excitation whose current is shown on the body; shared by the RCS and the current view */
  exc: number;
  setExc: (e: number) => void;
  frame: ResultsFrame;
}

/** Puts a result view into the page: its own drawer sections, its tools in the bar, and the stage. */
export type ResultsFrame = (parts: { sections?: ReactNode; tools?: ReactNode; scroll?: boolean; stage: ReactNode }) => ReactNode;

export function sphereRadiusFromGeometry(g: Geometry | undefined): number | undefined {
  const shape = g?.shape ?? g?.params?.shape;
  if (!g || shape !== 'sphere') return undefined;
  const r = Number(g.params.radius);
  if (Number.isFinite(r) && r > 0) return r;
  return (g.bbox_max[0] - g.bbox_min[0]) / 2;
}
