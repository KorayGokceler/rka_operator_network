/**
 * Single typed API client. Everything in the UI goes through this module so the
 * in-browser mock (src/api/mock) can be swapped in via `setTransport`.
 */
import type {
  ConvergenceResponse,
  CreateJobRequest,
  CurrentsResponse,
  DatasetImportRequest,
  DatasetImportedJob,
  DatasetList,
  DatasetCatalog,
  Estimate,
  GenerateGeometryRequest,
  Geometry,
  Health,
  Job,
  MeshData,
  MeshJson,
  MieBistatic,
  MieMonostatic,
  RcsPol,
  RemeshRequest,
  RcsResponse,
  ShapeDef,
  SolverEvent,
  SystemInfo,
} from './types';
import { getT } from '../i18n';

const API_BASE = '/api';

export class ApiError extends Error {
  status: number;
  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
  }
}

/** Minimal WebSocket surface used by the app (implemented by the browser and by the mock). */
export interface SocketLike {
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: string }) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  close(): void;
}

export type UploadProgressCb = (loaded: number, total: number) => void;

export interface Transport {
  fetch: (input: string, init?: RequestInit) => Promise<Response>;
  createSocket: (url: string) => SocketLike;
  /** multipart POST with upload progress (fetch cannot report it); optional, falls back to `fetch` */
  upload?: (input: string, form: FormData, onProgress: UploadProgressCb) => Promise<Response>;
}

/** XMLHttpRequest based upload: the only way to observe upload progress in browsers. */
function xhrUpload(input: string, form: FormData, onProgress: UploadProgressCb): Promise<Response> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', input);
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) onProgress(ev.loaded, ev.total);
    };
    xhr.onload = () => resolve(new Response(xhr.responseText, { status: xhr.status, statusText: xhr.statusText }));
    xhr.onerror = () => reject(new Error(getT().errors.network));
    xhr.onabort = () => reject(new Error(getT().errors.uploadAborted));
    xhr.ontimeout = () => reject(new Error(getT().errors.timeout));
    xhr.send(form);
  });
}

const defaultTransport: Transport = {
  fetch: (input, init) => window.fetch(input, init),
  createSocket: (url) => new WebSocket(url) as unknown as SocketLike,
  upload: xhrUpload,
};

let transport: Transport = defaultTransport;

export function setTransport(t: Transport | null): void {
  transport = t ?? defaultTransport;
}

/* ------------------------------------------------------------- URL building */

export type QueryValue = string | number | boolean | null | undefined;

export function buildQuery(params?: Record<string, QueryValue>): string {
  if (!params) return '';
  const parts: string[] = [];
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null) continue;
    parts.push(`${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`);
  }
  return parts.length ? `?${parts.join('&')}` : '';
}

export function apiUrl(path: string, params?: Record<string, QueryValue>): string {
  const p = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE}${p}${buildQuery(params)}`;
}

export function wsUrl(jobId: string, loc: Pick<Location, 'protocol' | 'host'> = window.location): string {
  const proto = loc.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${loc.host}${API_BASE}/jobs/${encodeURIComponent(jobId)}/events`;
}

export const urls = {
  download: (jobId: string) => apiUrl(`/jobs/${encodeURIComponent(jobId)}/results/download`),
  bundle: (jobId: string, mesh: boolean) => apiUrl(`/jobs/${encodeURIComponent(jobId)}/bundle`, mesh ? undefined : { mesh: 'false' }),
};

/* -------------------------------------------------------------------- core */

async function parseError(res: Response): Promise<ApiError> {
  let detail = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    if (body && typeof body.detail === 'string') detail = body.detail;
    else if (body && Array.isArray(body.detail)) {
      detail = body.detail.map((d: { msg?: string }) => d.msg ?? JSON.stringify(d)).join('; ');
    }
  } catch {
    /* non-JSON body */
  }
  return new ApiError(res.status, detail);
}

async function request(path: string, init?: RequestInit, params?: Record<string, QueryValue>): Promise<Response> {
  let res: Response;
  try {
    res = await transport.fetch(apiUrl(path, params), init);
  } catch (e) {
    throw new ApiError(0, getT().errors.unreachable((e as Error).message));
  }
  if (!res.ok) throw await parseError(res);
  return res;
}

async function json<T>(path: string, init?: RequestInit, params?: Record<string, QueryValue>): Promise<T> {
  const res = await request(path, init, params);
  return (await res.json()) as T;
}

function jsonBody(method: string, body: unknown): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
}

/** A file made by the server from a JSON request. */
export const requestBlob = async (path: string, body: unknown): Promise<Blob> => (await request(path, jsonBody('POST', body))).blob();

const enc = encodeURIComponent;

/* ------------------------------------------------------------------- system */

export const getHealth = () => json<Health>('/health');
export const getSystem = () => json<SystemInfo>('/system');

/* --------------------------------------------------------------- geometries */

export const listGeometries = () => json<Geometry[]>('/geometries');
export const getShapes = () => json<ShapeDef[]>('/geometries/shapes');
export const getGeometry = (id: string) => json<Geometry>(`/geometries/${enc(id)}`);
export const generateGeometry = (req: GenerateGeometryRequest) =>
  json<Geometry>('/geometries/generate', jsonBody('POST', req));

/**
 * Uploads a mesh / CAD file. The backend answers as soon as the file is stored: the geometry comes back
 * with `status: "processing"` (CAD import, healing and meshing continue in the background; poll
 * `getGeometry` / `listGeometries`). `onProgress` reports the bytes sent to the server.
 */
export async function uploadGeometry(
  file: File,
  scale: number,
  name?: string,
  edgeLength?: number,
  onProgress?: UploadProgressCb,
): Promise<Geometry> {
  const form = new FormData();
  form.append('file', file);
  if (edgeLength !== undefined) form.append('edge_length_m', String(edgeLength));
  form.append('scale', String(scale));
  if (name) form.append('name', name);
  if (onProgress && transport.upload) {
    let res: Response;
    try {
      res = await transport.upload(apiUrl('/geometries/upload'), form, onProgress);
    } catch (e) {
      throw new ApiError(0, getT().errors.unreachable((e as Error).message));
    }
    if (!res.ok) throw await parseError(res);
    return (await res.json()) as Geometry;
  }
  return json<Geometry>('/geometries/upload', { method: 'POST', body: form });
}

/** Re-mesh a CAD / generated geometry at a new size (no re-upload); returns immediately with status "processing". */
export const remeshGeometry = (id: string, req: RemeshRequest) =>
  json<Geometry>(`/geometries/${enc(id)}/remesh`, jsonBody('POST', req));

export async function deleteGeometry(id: string): Promise<void> {
  await request(`/geometries/${enc(id)}`, { method: 'DELETE' });
}

export const getEstimate = (id: string, frequencyHz: number) =>
  json<Estimate>(`/geometries/${enc(id)}/estimate`, undefined, { frequency_hz: frequencyHz });

/** Parse the little-endian mesh.bin layout: u32 Nv, u32 Nt, f32[3Nv], u32[3Nt]. */
export function parseMeshBin(buf: ArrayBuffer): MeshData {
  const head = new DataView(buf);
  const nv = head.getUint32(0, true);
  const nt = head.getUint32(4, true);
  const vOff = 8;
  const tOff = vOff + nv * 12;
  if (buf.byteLength < tOff + nt * 12) throw new Error(getT().errors.meshBin);
  // copy to guarantee alignment independent of byteOffset
  const vertices = new Float32Array(buf.slice(vOff, vOff + nv * 12));
  const triangles = new Uint32Array(buf.slice(tOff, tOff + nt * 12));
  return { vertices, triangles };
}

function meshFromJson(m: MeshJson): MeshData {
  return { vertices: Float32Array.from(m.vertices), triangles: Uint32Array.from(m.triangles) };
}

/** Prefers the compact binary endpoint and falls back to JSON. */
export async function getMesh(id: string): Promise<MeshData> {
  try {
    const res = await request(`/geometries/${enc(id)}/mesh.bin`);
    return parseMeshBin(await res.arrayBuffer());
  } catch (e) {
    if (e instanceof ApiError && e.status === 0) throw e;
  }
  return meshFromJson(await json<MeshJson>(`/geometries/${enc(id)}/mesh`));
}

/* --------------------------------------------------------------------- jobs */

export const listDatasets = (refresh = false) =>
  json<DatasetList>('/datasets', undefined, refresh ? { refresh: 'true' } : undefined);
export const getDatasetCatalog = (refresh = false) =>
  json<DatasetCatalog>('/datasets/catalog', undefined, refresh ? { refresh: 'true' } : undefined);
export const importDataset = (req: DatasetImportRequest) =>
  json<{ jobs: DatasetImportedJob[] }>('/datasets/import', jsonBody('POST', req));

export const listJobs = () => json<Job[]>('/jobs');
export const getJob = (id: string) => json<Job>(`/jobs/${enc(id)}`);
export const createJob = (req: CreateJobRequest) => json<Job>('/jobs', jsonBody('POST', req));
export async function deleteJob(id: string): Promise<void> {
  await request(`/jobs/${enc(id)}`, { method: 'DELETE' });
}

/** Fetches the HDF5 result through the active transport (used where a plain link cannot reach the API, i.e. mock mode). */
export async function fetchResultFile(jobId: string): Promise<Blob> {
  const res = await request(`/jobs/${enc(jobId)}/results/download`);
  return res.blob();
}

/* ------------------------------------------------------------------ results */

export interface RcsQuery {
  tx: RcsPol;
  rx: RcsPol;
  /** monostatic φ-cut: all θ at this φ */
  excitation_phi_deg?: number;
  /** monostatic θ-cut: all φ at this θ (azimuth sweep) */
  excitation_theta_deg?: number;
  incidence_index?: number;
}

export const getRcs = (jobId: string, q: RcsQuery) =>
  json<RcsResponse>(`/jobs/${enc(jobId)}/results/rcs`, undefined, { ...q });

export const getCurrents = (jobId: string, excitation: number) =>
  json<CurrentsResponse>(`/jobs/${enc(jobId)}/results/currents`, undefined, { excitation });

export const getConvergence = (jobId: string) =>
  json<ConvergenceResponse>(`/jobs/${enc(jobId)}/results/convergence`);

/* ---------------------------------------------------------------- reference */

export const getMieMonostatic = (radiusM: number, frequencyHz: number) =>
  json<MieMonostatic>('/reference/mie', undefined, {
    radius_m: radiusM,
    frequency_hz: frequencyHz,
    mode: 'monostatic',
  });

export const getMieBistatic = (
  radiusM: number,
  frequencyHz: number,
  phiDeg: number,
  thetaStart: number,
  thetaStop: number,
  thetaStep: number,
) =>
  json<MieBistatic>('/reference/mie', undefined, {
    radius_m: radiusM,
    frequency_hz: frequencyHz,
    mode: 'bistatic',
    phi_deg: phiDeg,
    theta_start: thetaStart,
    theta_stop: thetaStop,
    theta_step: thetaStep,
  });

/* ---------------------------------------------------------------- websocket */

export type StreamConnectionState = 'connecting' | 'open' | 'reconnecting' | 'closed';

export interface JobStreamHandlers {
  /** consulted before reconnecting after an unexpected close; return false to stop */
  shouldReconnect?: () => boolean;
  onEvent: (ev: SolverEvent) => void;
  /** called at the start of every (re)connection, because the backend replays all events */
  onReset: () => void;
  onState: (s: StreamConnectionState) => void;
}

const TERMINAL = new Set(['completed', 'failed', 'cancelled']);

/**
 * Opens the job event stream with automatic reconnection (exponential backoff).
 * The backend replays all events on connect, so the consumer resets its state first.
 * Returns a disposer.
 */
export function openJobStream(jobId: string, h: JobStreamHandlers): () => void {
  let socket: SocketLike | null = null;
  let disposed = false;
  let attempt = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let terminal = false;

  const connect = () => {
    if (disposed) return;
    h.onState(attempt === 0 ? 'connecting' : 'reconnecting');
    let sock: SocketLike;
    try {
      sock = transport.createSocket(wsUrl(jobId));
    } catch {
      schedule();
      return;
    }
    socket = sock;
    sock.onopen = () => {
      attempt = 0;
      h.onReset();
      h.onState('open');
    };
    sock.onmessage = (m) => {
      try {
        const ev = JSON.parse(m.data) as SolverEvent;
        if (ev.event === 'status' && TERMINAL.has(ev.status)) terminal = true;
        if (ev.event === 'done' || ev.event === 'error') terminal = true;
        h.onEvent(ev);
      } catch {
        /* ignore malformed frame */
      }
    };
    sock.onerror = () => {
      /* onclose follows */
    };
    sock.onclose = (ev) => {
      if (disposed) return;
      socket = null;
      // 1000 = server finished the stream normally; 4404 = unknown job
      const code = (ev as { code?: number } | undefined)?.code;
      if (terminal || code === 1000 || code === 4404 || h.shouldReconnect?.() === false) {
        h.onState('closed');
        return;
      }
      schedule();
    };
  };

  const schedule = () => {
    if (disposed) return;
    h.onState('reconnecting');
    const delay = Math.min(10000, 500 * 2 ** attempt);
    attempt += 1;
    timer = setTimeout(connect, delay);
  };

  connect();

  return () => {
    disposed = true;
    if (timer) clearTimeout(timer);
    if (socket) {
      socket.onclose = null;
      socket.close();
    }
  };
}

/* ---------------------------------------------------- shared helpers (training API module) */

/** JSON request helpers for API modules kept in their own files (src/api/training.ts). */
export const apiJson = json;
export const apiJsonBody = jsonBody;

/* --------------------------------------------------------------------- demo */

/**
 * Binary response through the active transport (live demo payloads, see src/api/demo.ts); `init.signal` aborts it.
 * Returns null for 204 (the server dropped a request that a newer one superseded).
 */
export async function requestArrayBuffer(path: string, init?: RequestInit): Promise<ArrayBuffer | null> {
  const res = await request(path, init);
  if (res.status === 204) return null;
  return res.arrayBuffer();
}

export const requestJson = json;
