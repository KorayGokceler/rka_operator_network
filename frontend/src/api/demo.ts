/**
 * Live demo API (/api/demo/*): families of morphable aircraft shards, morph and surrogate prediction.
 *
 * Binary payload of /morph and /predict (little-endian):
 *   "RKAD" | u32 json length | json meta | arrays (4-byte aligned; meta.arrays = [{name, dtype, offset, count}])
 *   vertices f32 (3 Nv), current f16 (Nt, |J| / meta.current.max), ref_vertices f32, ref_current f16,
 *   diff_current f16 (Nt, |J_model - J_ref| / meta.diff.max; only when meta.diff.available).
 */
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { ApiError, parseMeshBin, requestArrayBuffer, requestJson } from './client';
import type { MeshData, Polarization } from './types';
import { getT } from '../i18n';

export interface DemoParamSpec {
  name: string;
  lo: number;
  hi: number;
  default: number;
  /** "deg" or "-" (relative change) */
  unit: string;
  description: string;
}

export interface DemoModel {
  path: string;
  name: string;
  /** exact: trained on this shard file; family: same family / profile / topology; pattern: training glob looks alike */
  match: 'exact' | 'family' | 'pattern' | null;
  token_budget?: number | null;
  backbone?: string | null;
  decoder?: string | null;
  /** rcs (RcsOperator) | abupt (AbuptOperator) */
  arch?: string | null;
  /** val_loss of the best checkpoint (lower is better) */
  val_loss?: number | null;
  loaded: boolean;
}

export interface DemoFamily {
  id: string;
  name: string;
  family: string;
  profile: string;
  files: { path: string; name: string }[];
  n_designs: number;
  n_unknowns: number;
  n_triangles: number;
  params: DemoParamSpec[];
  frequencies_hz: number[];
  phi_deg: number[];
  theta_deg: number[];
  polarizations: string[];
  base_mesh: string;
  base_ready: boolean;
  models: DemoModel[];
  other_models: DemoModel[];
}

export interface DemoFamilies {
  families: DemoFamily[];
  n_models: number;
  device: string;
}

export interface DemoTimings {
  morph_ms: number;
  total_ms: number;
  model_load_ms?: number;
  features_ms?: number;
  features_cached?: boolean;
  encode_ms?: number;
  encode_cached?: boolean;
  current_ms?: number;
  head_ms?: number;
  currents_ms?: number;
  reference_ms?: number;
  /** pure GPU time (CUDA events, input upload to last read-back); absent on the CPU */
  gpu_ms?: number;
  /** feature building -> σ of every excitation on the host (no lock wait, |J| data, packing, network) */
  solve_ms?: number;
  n_exc?: number;
}

export interface DemoBenchmarkTimes {
  features_ms?: number;
  encode_ms?: number;
  head_ms?: number;
  gpu_ms?: number;
  solve_ms?: number;
}

export interface DemoBenchmark {
  family: string;
  model: string;
  device: string;
  device_name: string;
  frequency_hz: number;
  n_rwg: number;
  n_exc: number;
  repeats: number;
  runs: DemoBenchmarkTimes[];
  median: DemoBenchmarkTimes;
  per_exc_ms: number;
}

export interface DemoRcsCut {
  phi_deg: number[];
  co_dbsm: (number | null)[];
  cross_dbsm: (number | null)[];
  at_phi_dbsm?: number | null;
}

export interface DemoCurrentMeta {
  max: number;
  min: number;
  unit: string;
  theta_deg: number;
  phi_deg: number;
  pol: string;
}

export interface DemoReference {
  design: string;
  file: string;
  split: string;
  params: Record<string, number>;
  distance: number;
  frequency_hz: number;
  rcs: DemoRcsCut | null;
  current: DemoCurrentMeta | null;
}

/** A validation design of the selected model's training data (GET /demo/families/{id}/val). */
export interface DemoValExample {
  design: string;
  file: string;
  /** split as the training run sees it (data.val_fraction carve-out applied) */
  split: string;
  /** split stored in the shard */
  stored_split: string;
  params: Record<string, number>;
  /** the design's own frequencies (data.freq_indices applied) */
  frequencies_hz: number[];
}

export interface DemoValExamples {
  family: string;
  model: string | null;
  val_fraction: number;
  val_splits: string[];
  /** run: the run's training shards were found; family: all files of the family */
  source: 'run' | 'family';
  examples: DemoValExample[];
}

/** Model vs. solver current on the reference design: only when the model ran on that design at its stored φ / frequency. */
export interface DemoDiffMeta {
  available: boolean;
  /** why not: no stored current, other geometry, other φ or other frequency */
  reason: 'no_reference' | 'geometry' | 'phi' | 'frequency' | null;
  max?: number;
  min?: number;
  unit?: string;
  /** area-weighted surface L2: ||J_model - J_ref|| / ||J_ref|| */
  rel_l2?: number;
  /** relative L2 of the RWG coefficients */
  coef_rel_l2?: number;
  phi_deg?: number;
}

export interface DemoMeta {
  family: string;
  params: Record<string, number>;
  n_vertices: number;
  n_triangles: number;
  frequency_hz?: number;
  theta_deg?: number;
  phi_deg?: number;
  pol?: string;
  model?: { path: string; name: string; device: string } | null;
  current?: DemoCurrentMeta | null;
  rcs?: DemoRcsCut | null;
  reference?: DemoReference | null;
  diff?: DemoDiffMeta | null;
  timings: DemoTimings;
}

export interface DemoPayload {
  meta: DemoMeta;
  vertices?: Float32Array;
  /** |J| per triangle in A/m */
  current?: Float32Array;
  refVertices?: Float32Array;
  refCurrent?: Float32Array;
  /** |J_model - J_ref| per triangle in A/m (on the reference geometry) */
  diffCurrent?: Float32Array;
  /** browser round trip (request -> parsed) */
  clientMs: number;
}

export interface DemoPredictRequest {
  family: string;
  model: string | null;
  params: Record<string, number>;
  frequency_hz: number;
  phi_deg: number;
  pol: Polarization;
  want_rcs: boolean;
  want_vertices: boolean;
  reference: boolean;
}

/** Calibrated confidence of a σ cut (surrogate/rka_surrogate/confidence.py; docs/research/confidence.md). */
export interface DemoConfidence {
  /** probability that the RMS error of the cut stays below tol_db */
  score: number;
  tol_db: number;
  level: 'high' | 'medium' | 'low' | 'outside';
  /** why the calibration does not apply: farther from the training designs / at another frequency */
  outside: ('shape' | 'frequency')[];
  /** [tolerance in dB, probability] */
  prob_within: [number, number][];
  /** coverage of the error bars and bounds, e.g. 0.9 */
  band_level: number;
  phi_deg: number[];
  /** half width of the error bar per angle */
  band_db: (number | null)[];
  rms_bound_db: number | null;
  current: { phi_deg: number; rel_err_bound: number | null } | null;
  n_designs: number;
}

export interface DemoConfidenceResult {
  family: string;
  /** model of the request (added by the client) */
  model: string;
  params: Record<string, number>;
  frequency_hz: number;
  phi_deg: number;
  pol: string;
  /** stale: the calibration belongs to other model weights */
  status: 'ok' | 'none' | 'stale';
  confidence: DemoConfidence | null;
}

export interface DemoConfidenceStatus {
  status: 'ok' | 'none' | 'stale';
  n_val_designs: number;
  min_designs: number;
  info: {
    n_designs: number;
    spread: { kind: 'members' | 'anchor_draws' | 'none'; n: number };
    cross_check: { level: number; coverage_point: number | null } | null;
  } | null;
  job: { status: 'running' | 'done' | 'failed'; done: number; total: number; error: string | null } | null;
}

export interface DemoConfidenceRequest {
  family: string;
  model: string;
  params: Record<string, number>;
  frequency_hz: number;
  phi_deg: number;
  pol: Polarization;
}

/* ----------------------------------------------------------------- decoding */

let F16: Float32Array | null = null;

function f16Table(): Float32Array {
  if (F16) return F16;
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    if (e === 0) t[h] = s * f * 2 ** -24;
    else if (e === 31) t[h] = f ? NaN : s * Infinity;
    else t[h] = s * (1 + f / 1024) * 2 ** (e - 15);
  }
  F16 = t;
  return t;
}

/** IEEE half floats (as u16) -> Float32Array, multiplied by `scale`. */
export function decodeF16(u16: Uint16Array, scale = 1): Float32Array {
  const t = f16Table();
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = t[u16[i]] * scale;
  return out;
}

export function parseDemoPayload(buf: ArrayBuffer, clientMs = 0): DemoPayload {
  const magic = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
  if (buf.byteLength < 8 || String.fromCharCode(...magic) !== 'RKAD') throw new Error(getT().errors.demoCorrupt);
  const n = new DataView(buf).getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n))) as DemoMeta & {
    arrays: { name: string; dtype: 'f32' | 'f16'; offset: number; count: number }[];
  };
  const raw: Record<string, Float32Array | Uint16Array> = {};
  for (const a of meta.arrays) {
    const bytes = a.count * (a.dtype === 'f32' ? 4 : 2);
    if (a.offset + bytes > buf.byteLength) throw new Error(getT().errors.demoShort);
    const slice = buf.slice(a.offset, a.offset + bytes);
    raw[a.name] = a.dtype === 'f32' ? new Float32Array(slice) : new Uint16Array(slice);
  }
  const out: DemoPayload = { meta, clientMs };
  if (raw.vertices instanceof Float32Array) out.vertices = raw.vertices;
  if (raw.current instanceof Uint16Array) out.current = decodeF16(raw.current, meta.current?.max ?? 1);
  if (raw.ref_vertices instanceof Float32Array) out.refVertices = raw.ref_vertices;
  if (raw.ref_current instanceof Uint16Array) out.refCurrent = decodeF16(raw.ref_current, meta.reference?.current?.max ?? 1);
  if (raw.diff_current instanceof Uint16Array) out.diffCurrent = decodeF16(raw.diff_current, meta.diff?.max ?? 1);
  return out;
}

/* ------------------------------------------------------------------ requests */

export const getDemoFamilies = (refresh = false) =>
  requestJson<DemoFamilies>('/demo/families', undefined, refresh ? { refresh: true } : undefined);

export async function getDemoBaseMesh(familyId: string): Promise<MeshData> {
  const buf = await requestArrayBuffer(`/demo/families/${encodeURIComponent(familyId)}/mesh.bin`);
  if (!buf) throw new ApiError(500, getT().errors.baseMesh);
  return parseMeshBin(buf);
}

export const getDemoValExamples = (familyId: string, model: string | null) =>
  requestJson<DemoValExamples>(`/demo/families/${encodeURIComponent(familyId)}/val`, undefined, model ? { model } : undefined);

export const warmupDemo = (family: string, model: string | null) =>
  requestJson<{ family: string; model: { device: string; load_seconds: number } | null }>('/demo/warmup', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ family, model }),
  });

/** Cold, all-excitation timing of one (geometry, frequency): the fair counterpart of one solver run. */
export const benchmarkDemo = (body: { family: string; model: string; params: Record<string, number>; frequency_hz: number; repeats?: number }) =>
  requestJson<DemoBenchmark>('/demo/benchmark', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

async function postRetry<R>(path: string, body: unknown, read: (buf: ArrayBuffer, ms: number) => R, signal?: AbortSignal): Promise<R> {
  // the server answers 204 when it dropped the request: superseded by a newer one (then the signal is aborted
  // here as well) or, for a σ cut, paused for a waiting current request -> ask again
  for (let attempt = 0; attempt < 20; attempt++) {
    const t0 = performance.now();
    const buf = await requestArrayBuffer(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
    if (buf) return read(buf, performance.now() - t0);
    if (signal?.aborted) break;
  }
  throw new ApiError(499, getT().errors.superseded);
}

const postBinary = (path: string, body: unknown, signal?: AbortSignal) => postRetry(path, body, parseDemoPayload, signal);

export const postDemoConfidence = (req: DemoConfidenceRequest, signal?: AbortSignal) =>
  postRetry('/demo/confidence', req, (buf) => ({ ...JSON.parse(new TextDecoder().decode(buf)), model: req.model }) as DemoConfidenceResult, signal);

export const getDemoConfidenceStatus = (familyId: string, model: string) =>
  requestJson<DemoConfidenceStatus>(`/demo/families/${encodeURIComponent(familyId)}/confidence`, undefined, { model });

export const calibrateDemo = (family: string, model: string) =>
  requestJson<DemoConfidenceStatus['job']>('/demo/confidence/calibrate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ family, model }),
  });

export const postDemoMorph = (family: string, params: Record<string, number>, signal?: AbortSignal) =>
  postBinary('/demo/morph', { family, params }, signal);

export const postDemoPredict = (req: DemoPredictRequest, signal?: AbortSignal) => postBinary('/demo/predict', req, signal);

/* --------------------------------------------------------------------- hooks */

const SHORT = { staleTime: Infinity, gcTime: 30_000, retry: 0, meta: { silent: true } } as const;

export const useDemoFamilies = () =>
  useQuery({ queryKey: ['demo', 'families'], queryFn: () => getDemoFamilies(), staleTime: 60_000, retry: 1, meta: { silent: true } });

export const useDemoBaseMesh = (familyId: string | null) =>
  useQuery({
    queryKey: ['demo', 'mesh', familyId],
    queryFn: () => getDemoBaseMesh(familyId!),
    enabled: !!familyId,
    staleTime: Infinity,
    gcTime: 10 * 60_000,
    retry: 1,
    meta: { silent: true },
  });

/** Validation designs of the model's training data; fetched on demand (the "Doğrulama örneği aç" button). */
export const useDemoValExamples = (familyId: string | null, model: string | null, enabled: boolean) =>
  useQuery({
    queryKey: ['demo', 'val', familyId, model],
    queryFn: () => getDemoValExamples(familyId!, model),
    enabled: !!familyId && enabled,
    staleTime: 60_000,
    retry: 0,
    meta: { silent: true },
  });

/** Loads the base mesh and the model on the server once per (family, model); predictions wait for it. */
export const useDemoWarmup = (familyId: string | null, model: string | null) =>
  useQuery({
    queryKey: ['demo', 'warmup', familyId, model],
    queryFn: () => warmupDemo(familyId!, model),
    enabled: !!familyId,
    staleTime: Infinity,
    gcTime: 10 * 60_000,
    retry: 0,
    meta: { silent: true },
  });

export const paramsKey = (p: Record<string, number>) =>
  Object.keys(p)
    .sort()
    .map((k) => `${k}=${p[k].toPrecision(6)}`)
    .join('&');

/** Morphed vertices; stale requests are aborted when the parameters move on (query key change). */
export const useDemoMorph = (familyId: string | null, params: Record<string, number>, enabled = true) =>
  useQuery({
    queryKey: ['demo', 'morph', familyId, paramsKey(params)],
    queryFn: ({ signal }) => postDemoMorph(familyId!, params, signal),
    enabled: !!familyId && enabled,
    placeholderData: keepPreviousData,
    ...SHORT,
  });

export const useDemoPredict = (req: DemoPredictRequest | null, enabled = true) =>
  useQuery({
    queryKey: ['demo', 'predict', req ? { ...req, params: paramsKey(req.params) } : null],
    queryFn: ({ signal }) => postDemoPredict(req!, signal),
    enabled: !!req && enabled,
    placeholderData: keepPreviousData,
    ...SHORT,
  });

/** Calibration state of a model; polled while a calibration runs. */
export const useDemoConfidenceStatus = (familyId: string, model: string | null, enabled = true) =>
  useQuery({
    queryKey: ['demo', 'confidence-status', familyId, model],
    queryFn: () => getDemoConfidenceStatus(familyId, model!),
    enabled: !!model && enabled,
    refetchInterval: (q) => (q.state.data?.job?.status === 'running' ? 1000 : false),
    staleTime: 60_000,
    retry: 0,
    meta: { silent: true },
  });

export const useDemoConfidence = (req: DemoConfidenceRequest | null, enabled = true) =>
  useQuery({
    queryKey: ['demo', 'confidence', req ? { ...req, params: paramsKey(req.params) } : null],
    queryFn: ({ signal }) => postDemoConfidence(req!, signal),
    enabled: !!req && enabled,
    placeholderData: keepPreviousData,
    ...SHORT,
  });
