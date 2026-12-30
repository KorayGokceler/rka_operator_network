/**
 * Live design page of the parametric UAV (/api/demo/uav/*, backend/app/demo_uav.py): every design has its own mesh.
 * A coarse shape follows the sliders; the real mesh and the model run as a job on the server.
 */
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { ApiError, requestArrayBuffer, requestJson } from './client';
import { decodeF16, readRkad, type DemoCurrentMeta, type DemoDiffMeta, type ModelDomain } from './demo';
import type { MeshData, Polarization } from './types';
import { getT } from '../i18n';

export interface UavDesign {
  id: string;
  split: string;
  n_unknowns: number;
  params: Record<string, number>;
}

export interface UavSolved {
  phi_deg: number[];
  co_dbsm: (number | null)[];
  cross_dbsm: (number | null)[];
  /** is the current of this angle stored as well */
  current: boolean[];
}

export interface UavResults {
  design: string;
  split: string;
  n_unknowns: number;
  params: Record<string, number>;
  results: { frequency_hz: number; pols: Record<string, UavSolved> }[];
}

export interface UavFinished {
  key: string;
  design: string | null;
  n_unknowns: number;
  runs: string[];
  params: Record<string, number>;
}

export type UavStage = 'queue' | 'mesh' | 'model' | 'features' | 'geometry' | 'currents' | 'cut';

export interface UavCut {
  phi_deg: number[];
  co_dbsm: (number | null)[];
  cross_dbsm: (number | null)[];
  frequency_hz: number;
  pol: string;
  done: number;
  total: number;
}

export interface UavJob {
  id: string;
  /** finished design on the server (UavFinished.key) */
  key: string;
  design: string | null;
  model: string | null;
  state: 'running' | 'done' | 'failed' | 'cancelled';
  stage: UavStage;
  fraction: number;
  error: string | null;
  /** the current can be asked for; the RCS cut may still be running */
  ready: boolean;
  n_unknowns: number | null;
  /** seconds per stage */
  stages: Partial<Record<UavStage, number>>;
  cut: UavCut | null;
  domain?: ModelDomain | null;
}

export interface UavComputeRequest {
  family: string;
  params: Record<string, number>;
  model: string | null;
  frequency_hz: number;
  pol: Polarization;
  step_deg: number;
  client: string;
}

export interface UavCurrentMeta {
  key: string;
  design: string | null;
  frequency_hz: number;
  phi_deg: number;
  theta_deg: number;
  pol: string;
  model: { path: string; name: string; device: string } | null;
  sigma_dbsm: number | null;
  current: DemoCurrentMeta | null;
  reference: { design: string; split: string; sigma_dbsm: number | null; current: DemoCurrentMeta } | null;
  diff: DemoDiffMeta | null;
  domain?: ModelDomain | null;
  timings: { model_ms?: number; reference_ms?: number; total_ms: number };
}

export interface UavCurrent {
  meta: UavCurrentMeta;
  /** |J| per triangle in A/m: model, solver, |J_model - J_solver| */
  current?: Float32Array;
  refCurrent?: Float32Array;
  diffCurrent?: Float32Array;
}

const post = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
  signal,
});
const fam = (id: string) => `/demo/uav/families/${encodeURIComponent(id)}`;

/** Real mesh of a finished design (demo_uav.encode_mesh): coordinates u16 over the bounding box, triangle corners as
 * "vertices seen so far - index"; the bytes of all numbers are stored plane by plane. */
export function parseUavMesh(buf: ArrayBuffer): MeshData {
  const bytes = new Uint8Array(buf);
  if (buf.byteLength < 8 || String.fromCharCode(...bytes.subarray(0, 4)) !== 'RKAM') throw new Error(getT().errors.meshBin);
  const n = new DataView(buf).getUint32(4, true);
  const h = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))) as { n_vertices: number; n_triangles: number; lo: number[]; hi: number[] };
  const nv = 3 * h.n_vertices;
  const nt = 3 * h.n_triangles;
  const vo = 8 + n;
  const to = vo + 2 * nv;
  if (buf.byteLength < to + 4 * nt) throw new Error(getT().errors.meshBin);
  const vertices = new Float32Array(nv);
  const step = [0, 1, 2].map((k) => (h.hi[k] - h.lo[k]) / 65535);
  for (let i = 0; i < nv; i++) {
    const k = i % 3;
    vertices[i] = h.lo[k] + step[k] * (bytes[vo + i] + 256 * bytes[vo + nv + i]);
  }
  const triangles = new Uint32Array(nt);
  let seen = 0;
  for (let i = 0; i < nt; i++) {
    const d = bytes[to + i] + 256 * (bytes[to + nt + i] + 256 * (bytes[to + 2 * nt + i] + 256 * bytes[to + 3 * nt + i]));
    triangles[i] = seen - d;
    if (d === 0) seen++;
  }
  return { vertices, triangles };
}

/** Coarse shape of a parameter set; null when the server dropped the request for a newer one. */
export async function postUavShape(family: string, params: Record<string, number>, client: string): Promise<MeshData | null> {
  const buf = await requestArrayBuffer('/demo/uav/shape', post({ family, params, client }));
  if (!buf) return null;
  const { raw } = readRkad(buf);
  return { vertices: raw.vertices as Float32Array, triangles: raw.triangles as Uint32Array };
}

export const postUavCompute = (body: UavComputeRequest) => requestJson<UavJob>('/demo/uav/compute', post(body));
export const getUavJob = (id: string) => requestJson<UavJob>(`/demo/uav/jobs/${encodeURIComponent(id)}`);
export const cancelUavJob = (id: string) => requestJson<UavJob>(`/demo/uav/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' });
export const getUavRandom = (family: string) => requestJson<{ params: Record<string, number> }>(`${fam(family)}/random`);

const QUIET = { retry: 0, meta: { silent: true } } as const;

export const useUavDesigns = (family: string, model: string | null) =>
  useQuery({
    queryKey: ['demo', 'uav', 'designs', family, model],
    queryFn: () => requestJson<{ designs: UavDesign[] }>(`${fam(family)}/designs`, undefined, model ? { model } : undefined),
    staleTime: Infinity,
    placeholderData: keepPreviousData,
    ...QUIET,
  });

export const useUavResults = (family: string, design: string | null) =>
  useQuery({
    queryKey: ['demo', 'uav', 'results', family, design],
    queryFn: () => requestJson<UavResults>(`${fam(family)}/designs/${encodeURIComponent(design!)}`),
    enabled: !!design,
    staleTime: Infinity,
    ...QUIET,
  });

export const useUavFinished = (family: string) =>
  useQuery({
    queryKey: ['demo', 'uav', 'finished', family],
    queryFn: () => requestJson<{ designs: UavFinished[] }>(`${fam(family)}/finished`),
    ...QUIET,
  });

/** Starts the mesh processes and loads the model before they are needed. */
export const useUavWarmup = (family: string, model: string | null) =>
  useQuery({
    queryKey: ['demo', 'uav', 'warm', family, model],
    queryFn: () => requestJson<{ model: { device: string } | null }>('/demo/uav/warm', post({ family, model })),
    staleTime: Infinity,
    ...QUIET,
  });

/** Do the parts of this shape form one body? ok = null: not checked. */
export const useUavCheck = (family: string, params: Record<string, number>, key: string, client: string, enabled: boolean) =>
  useQuery({
    queryKey: ['demo', 'uav', 'check', family, key],
    queryFn: ({ signal }) => requestJson<{ ok: boolean | null; error: string | null }>('/demo/uav/check', post({ family, params, client }, signal)),
    enabled,
    staleTime: Infinity,
    gcTime: 60_000,
    ...QUIET,
  });

export const useUavMesh = (key: string | null) =>
  useQuery({
    queryKey: ['demo', 'uav', 'mesh', key],
    queryFn: async () => {
      const buf = await requestArrayBuffer(`/demo/uav/meshes/${encodeURIComponent(key!)}.bin`);
      if (!buf) throw new ApiError(500, getT().errors.meshBin);
      return parseUavMesh(buf);
    },
    enabled: !!key,
    staleTime: Infinity,
    gcTime: 60_000,
    ...QUIET,
  });

export interface UavCurrentRequest {
  key: string;
  model: string | null;
  frequency_hz: number;
  phi_deg: number;
  pol: Polarization;
}

export const useUavCurrent = (req: UavCurrentRequest | null) =>
  useQuery({
    queryKey: ['demo', 'uav', 'current', req],
    queryFn: async ({ signal }): Promise<UavCurrent> => {
      const buf = await requestArrayBuffer('/demo/uav/current', post(req, signal));
      if (!buf) throw new ApiError(499, getT().errors.superseded);
      const { meta, raw } = readRkad<UavCurrentMeta>(buf);
      const f16 = (x: unknown, max: number | undefined) => (x instanceof Uint16Array ? decodeF16(x, max ?? 1) : undefined);
      return {
        meta,
        current: f16(raw.current, meta.current?.max),
        refCurrent: f16(raw.ref_current, meta.reference?.current.max),
        diffCurrent: f16(raw.diff_current, meta.diff?.max),
      };
    },
    enabled: !!req,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    gcTime: 30_000,
    ...QUIET,
  });
