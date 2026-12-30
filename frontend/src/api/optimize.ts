/** Automatic design search (/api/optimize, backend/app/routers/optimize.py). */
import { useQuery } from '@tanstack/react-query';
import { requestJson } from './client';
import type { Polarization } from './types';

export type Goal = 'min' | 'max' | 'target';
export type Statistic = 'mean' | 'max' | 'p90';

export interface OptimizeRequest {
  name: string;
  family: string;
  model: string;
  /** start design; parameters that are not variables keep these values */
  base: Record<string, number>;
  variables: { name: string; lo: number; hi: number }[];
  frequencies_hz: number[];
  polarizations: Polarization[];
  phi_from: number;
  phi_to: number;
  phi_step: number;
  statistic: Statistic;
  goal: Goal;
  target_dbsm: number | null;
  /** inner volume against the start design */
  min_volume_ratio: number | null;
  /** distance to the training designs, 1 = as far as they are from each other; null: no limit */
  max_coverage: number | null;
  population: number;
  generations: number;
  patience: number;
  seed: number;
  /** accepted |model − solver| in dB; null: the test error of the model card, else no verdict */
  limit_db: number | null;
}

export interface FoundDesign {
  /** number in the search; 0 is the start design */
  n: number;
  generation: number;
  params: Record<string, number>;
  value_dbsm: number | null;
  score: number | null;
  volume: number | null;
  coverage: number | null;
  /** co-polar RCS [frequency][polarisation][angle] */
  curves?: number[][][] | null;
}

export interface Verification {
  n: number;
  geometry_id: string;
  jobs: string[];
  model_dbsm: number | null;
  state: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'deleted';
  fraction: number;
  error: string | null;
  solver_dbsm?: number;
  curves?: number[][][];
  /** verdict, once solved: model − solver, the limit held against it (null: none) and whether it holds */
  difference_db?: number | null;
  limit_db?: number | null;
  limit_source?: 'request' | 'model_card' | null;
  agrees?: boolean | null;
  /** excitations of the check that did not converge */
  not_converged?: number;
  /** the same design on a mesh with half the edge length */
  refined?: { jobs: string[]; state?: Verification['state']; solver_dbsm?: number; change_db?: number };
}

export interface OptimizeRunInfo {
  id: string;
  name: string;
  created_at: string;
  state: 'running' | 'done' | 'stopped' | 'failed';
  reason: 'converged' | 'user' | 'restart' | null;
  error: string | null;
  stage: 'model' | 'search' | null;
  request: OptimizeRequest;
  family_name: string;
  generation: number;
  evaluated: number;
  rejected: number;
  total: number;
  seconds: number;
  seconds_left: number | null;
  phi_deg: number[];
  base: FoundDesign | null;
  best: FoundDesign | null;
}

export interface OptimizeRun extends OptimizeRunInfo {
  top: FoundDesign[];
  history: { generation: number; evaluated: number; best_dbsm: number | null; median_dbsm: number | null; spread: number }[];
  /** [design number, dBsm, generation] of every allowed design */
  points: [number, number, number][];
  verifications: Verification[];
}

const path = (id: string) => `/optimize/runs/${encodeURIComponent(id)}`;
const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const startOptimization = (body: OptimizeRequest) => requestJson<OptimizeRunInfo>('/optimize/runs', json(body));
export const stopOptimization = (id: string) => requestJson<OptimizeRunInfo>(`${path(id)}/stop`, { method: 'POST' });
export const deleteOptimization = (id: string) => requestJson<{ deleted: boolean }>(path(id), { method: 'DELETE' });
export const verifyDesigns = (id: string, designs: number[], refine = false) =>
  requestJson<OptimizeRun>(`${path(id)}/verify`, json(refine ? { designs, refine } : { designs }));

export const useOptimizations = () =>
  useQuery({
    queryKey: ['optimize', 'runs'],
    queryFn: () => requestJson<{ runs: OptimizeRunInfo[] }>('/optimize/runs').then((r) => r.runs),
    refetchInterval: (q) => (q.state.data?.some((r) => r.state === 'running') ? 3000 : false),
    meta: { silent: true },
  });

export const checking = (r: OptimizeRun | undefined) => !!r?.verifications.some((v) => v.state === 'queued' || v.state === 'running');

export const useOptimization = (id: string | null) =>
  useQuery({
    queryKey: ['optimize', 'run', id],
    queryFn: () => requestJson<OptimizeRun>(path(id!)),
    enabled: !!id,
    refetchInterval: (q) => (q.state.data?.state === 'running' ? 1000 : checking(q.state.data) ? 2000 : false),
    retry: 0,
    meta: { silent: true },
  });
