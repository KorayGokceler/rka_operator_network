/**
 * In-browser mock of the whole REST + WebSocket API (docs/contracts/rest_api.md).
 * Installed via `setTransport(createMockTransport())` when VITE_MOCK=1.
 */
import type { SocketLike, Transport } from '../client';
import type {
  CadReport,
  ConvergenceResponse,
  CreateJobRequest,
  CurrentsResponse,
  Estimate,
  GenerateGeometryRequest,
  Geometry,
  GeometryProgress,
  Job,
  JobConfig,
  JobProgress,
  MeshEvent,
  RcsResponse,
  RemeshRequest,
  SolverStage,
  ShapeDef,
} from '../types';
import { SPEED_OF_LIGHT, toDbsm } from '../../lib/rcs';
import { isCadFile } from '../../lib/cad';
import { overallFraction } from '../../lib/jobProgress';
import { expandAngleSpec, expandExcitations, incidenceAngles, observationAngles } from '../../lib/angles';
import { mieBistatic, mieMonostatic } from '../../lib/mie';
import { generateShape, meshStats, parseObj, parseStl, type RawMesh } from './meshgen';
import { buildTimeline, lastIndexUpTo, resolveMethod, type TimedEvent } from './jobs';
import { type GeomInfo, modelCurrents, modelSigma, residualHistory, iterationsFor } from './physics';

/* ------------------------------------------------------------------ catalog */

export const SHAPES: ShapeDef[] = [
  { shape: 'sphere', label: 'Küre', params: [{ name: 'radius', label: 'Yarıçap', unit: 'm', default: 1.0, min: 0 }] },
  {
    shape: 'plate',
    label: 'Kare plaka',
    params: [
      { name: 'length', label: 'X boyu', unit: 'm', default: 1.0, min: 0 },
      { name: 'width', label: 'Y boyu', unit: 'm', default: 1.0, min: 0 },
    ],
  },
  { shape: 'cube', label: 'Küp', params: [{ name: 'side', label: 'Kenar', unit: 'm', default: 1.0, min: 0 }] },
  {
    shape: 'cylinder',
    label: 'Silindir',
    params: [
      { name: 'radius', label: 'Yarıçap', unit: 'm', default: 0.5, min: 0 },
      { name: 'length', label: 'Boy (z)', unit: 'm', default: 2.0, min: 0 },
    ],
  },
  {
    shape: 'ogive',
    label: 'Ogive',
    params: [
      { name: 'radius', label: 'Taban yarıçapı', unit: 'm', default: 0.5, min: 0 },
      { name: 'length', label: 'Boy (z)', unit: 'm', default: 2.0, min: 0 },
    ],
  },
  {
    shape: 'double_ogive',
    label: 'Çift ogive',
    params: [
      { name: 'radius', label: 'Maks. yarıçap', unit: 'm', default: 0.5, min: 0 },
      { name: 'length', label: 'Toplam boy (z)', unit: 'm', default: 2.4, min: 0 },
    ],
  },
  {
    shape: 'almond',
    label: 'Badem (NASA)',
    params: [
      { name: 'radius', label: 'Maks. yarıçap', unit: 'm', default: 0.4, min: 0 },
      { name: 'length', label: 'Boy (z)', unit: 'm', default: 2.5, min: 0 },
    ],
  },
  {
    shape: 'cone_sphere',
    label: 'Koni-küre',
    params: [
      { name: 'radius', label: 'Küre yarıçapı', unit: 'm', default: 0.5, min: 0 },
      { name: 'half_angle_deg', label: 'Koni yarı açısı', unit: '°', default: 12, min: 3, max: 45 },
    ],
  },
];

/* -------------------------------------------------------------------- state */

interface JobRecord {
  id: string;
  geometry_id: string;
  name: string;
  config: JobConfig;
  created_ms: number;
  start_ms: number;
  events: TimedEvent[];
  total: number;
  mesh: Omit<MeshEvent, 'event'>;
  cancelled_at?: number;
  /** seconds since start at which the job was cancelled */
}

/** Simulated background processing of a geometry (CAD import, re-mesh): finishes `duration` ms after `start`. */
interface PendingGeometry {
  start: number;
  duration: number;
  /** produces the final mesh (+ extra meta fields); throws to simulate a failure */
  finish: () => { mesh: RawMesh; extra: Partial<Geometry> };
  /** true: the CAD flavour (heal attempts in the progress text) */
  cad: boolean;
}

interface GeometryRecord {
  meta: Geometry;
  mesh: RawMesh;
  pending?: PendingGeometry;
}

interface State {
  geometries: Map<string, GeometryRecord>;
  jobs: Map<string, JobRecord>;
  seq: number;
}

export const DEFAULT_CONFIG: JobConfig = {
  frequency_hz: 3e8,
  formulation: { type: 'auto', alpha: 0.5 },
  method: 'auto',
  mlfma: { digits: 3, leaf_box_wavelengths: 0.25, near_field_precision: 'single' },
  solver: { type: 'auto', restart: 50, tol: 1e-3, max_iter: 1000, preconditioner: 'auto' },
  excitation: { mode: 'monostatic', theta_deg: { start: 0, stop: 180, step: 1 }, phi_deg: 0, polarizations: ['theta', 'phi'] },
  observation: { theta_deg: { start: 0, stop: 180, step: 1 }, phi_deg: 0 },
  outputs: { save_currents: 'first', save_coefficients: false },
};

function mergeConfig(partial: CreateJobRequest['config']): JobConfig {
  const d = DEFAULT_CONFIG;
  const p = partial as Partial<JobConfig>;
  const cfg: JobConfig = {
    frequency_hz: partial.frequency_hz,
    formulation: { ...d.formulation, ...p.formulation },
    method: p.method ?? d.method,
    mlfma: { ...d.mlfma, ...p.mlfma },
    solver: { ...d.solver, ...p.solver },
    excitation: { ...d.excitation, ...p.excitation },
    outputs: { ...d.outputs, ...p.outputs },
  };
  if (cfg.excitation.mode === 'bistatic') cfg.observation = { ...d.observation!, ...p.observation };
  return cfg;
}

function uid(prefix: string, state: State): string {
  state.seq += 1;
  return `${prefix}_${(0xa000 + state.seq * 977).toString(16).slice(-4)}${state.seq.toString(16)}`;
}

/* ---------------------------------------------------------------- HTTP utils */

class HttpError extends Error {
  status: number;
  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
  }
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));

/* ------------------------------------------------------------------ geometry */

function geomInfo(g: Geometry): GeomInfo {
  return { shape: g.shape ?? (g.params.shape as string | undefined), params: g.params, bbox_min: g.bbox_min, bbox_max: g.bbox_max };
}

function addGeometry(
  state: State,
  mesh: RawMesh,
  name: string,
  source: Geometry['source'],
  shape: string | undefined,
  params: Geometry['params'],
  ageMs = 0,
  meshSpec?: { frequency_hz?: number; elements_per_wavelength?: number },
): Geometry {
  const stats = meshStats(mesh);
  const meta: Geometry = {
    id: uid('g', state),
    name,
    source,
    created_at: new Date(Date.now() - ageMs).toISOString(),
    ...stats,
    params,
    shape,
    mesh_frequency_hz: meshSpec?.frequency_hz ?? null,
    elements_per_wavelength: meshSpec?.frequency_hz ? (meshSpec.elements_per_wavelength ?? 10) : null,
    status: 'ready',
    progress: null,
    error: null,
  };
  state.geometries.set(meta.id, { meta, mesh });
  return meta;
}

const EMPTY_STATS = {
  n_vertices: 0, n_triangles: 0, n_edges: 0, closed: false,
  bbox_min: [0, 0, 0] as [number, number, number], bbox_max: [0, 0, 0] as [number, number, number],
  max_edge_m: 0, mean_edge_m: 0,
};
const EMPTY_MESH: RawMesh = { vertices: new Float32Array(0), triangles: new Uint32Array(0) };

/** A geometry that is "processing" for `duration` ms before `finish()` yields its mesh (or throws). */
function addPendingGeometry(
  state: State,
  base: Pick<Geometry, 'name' | 'source' | 'params'> & Partial<Geometry>,
  pending: PendingGeometry,
): Geometry {
  const meta: Geometry = {
    id: uid('g', state),
    created_at: new Date().toISOString(),
    ...EMPTY_STATS,
    mesh_frequency_hz: null,
    elements_per_wavelength: null,
    ...base,
    status: 'processing',
    progress: { stage: 'queued', message: 'Sırada bekliyor', fraction: 0, attempt: null, n_attempts: null },
    error: null,
  };
  state.geometries.set(meta.id, { meta, mesh: EMPTY_MESH, pending });
  settle(state.geometries.get(meta.id)!);
  return meta;
}

const MOCK_HEAL_ATTEMPTS = 6;
/** simulated duration of a CAD import / re-mesh (the real one takes tens of seconds) */
export const MOCK_CAD_SECONDS = 4;
export const MOCK_REMESH_SECONDS = 2;

function mockProgress(p: PendingGeometry, f: number): GeometryProgress {
  const fraction = Math.round(f * 1000) / 1000;
  if (f <= 0) return { stage: 'queued', message: 'Sırada bekliyor', fraction, attempt: null, n_attempts: null };
  if (!p.cad) return { stage: 'mesh', message: 'Şekil ağlanıyor', fraction, attempt: null, n_attempts: null };
  if (f < 0.08) return { stage: 'import', message: 'CAD dosyası okunuyor', fraction, attempt: null, n_attempts: null };
  if (f < 0.6) {
    const k = Math.min(MOCK_HEAL_ATTEMPTS, 1 + Math.floor(((f - 0.08) / 0.52) * MOCK_HEAL_ATTEMPTS));
    return { stage: 'heal', message: `Onarım denemesi ${k}/${MOCK_HEAL_ATTEMPTS}`, fraction, attempt: k, n_attempts: MOCK_HEAL_ATTEMPTS };
  }
  if (f < 0.9) return { stage: 'mesh', message: 'Nihai ağ üretiliyor', fraction, attempt: null, n_attempts: null };
  if (f < 0.97) return { stage: 'repair', message: 'Ağ onarılıyor', fraction, attempt: null, n_attempts: null };
  return { stage: 'stats', message: 'Ağ istatistikleri', fraction, attempt: null, n_attempts: null };
}

/** Advance a simulated background operation: update status / progress, finish it when its time is up. */
function settle(rec: GeometryRecord): void {
  const p = rec.pending;
  if (!p) return;
  const elapsed = Date.now() - p.start;
  if (elapsed < p.duration) {
    rec.meta.status = 'processing';
    rec.meta.progress = mockProgress(p, elapsed / p.duration);
    return;
  }
  rec.pending = undefined;
  try {
    const { mesh, extra } = p.finish();
    rec.mesh = mesh;
    Object.assign(rec.meta, meshStats(mesh), extra, {
      status: 'ready',
      error: null,
      progress: { stage: 'done', message: 'Hazır', fraction: 1, attempt: null, n_attempts: null },
    });
  } catch (e) {
    rec.meta.status = 'failed';
    rec.meta.error = (e as Error).message;
    rec.meta.progress = { stage: 'failed', message: (e as Error).message, fraction: rec.meta.progress?.fraction ?? 0, attempt: null, n_attempts: null };
  }
}

function mockCadReport(filename: string, scale: number, g: Geometry, fromCache = false): CadReport {
  const iges = /\.(iges|igs)$/i.test(filename);
  const diag = Math.hypot(...g.bbox_max.map((x, i) => x - g.bbox_min[i]));
  return {
    format: iges ? 'IGES' : 'STEP',
    units_note: 'OpenCASCADE mm → m' + (scale !== 1 ? `, ek ölçek ×${scale}` : ''),
    scale,
    model_diagonal_m: diag,
    n_solids: iges ? 0 : 1,
    n_faces: 6,
    healed: true,
    tolerance_mm: null,
    attempts: [{ tol_mm: null, ok: true, boundary_edges: 0, filled_holes: 0, non_manifold_edges: 0, closed: true, n_triangles: g.n_triangles, seconds: 0.1 }],
    n_filled_holes: 0,
    filled_holes: [],
    max_filled_perimeter_m: 0,
    n_remaining_holes: 0,
    remaining_holes: [],
    remaining_boundary_edges: 0,
    non_manifold_edges: 0,
    closed: g.closed,
    fused_solids: 0,
    seconds: 0.1,
    warnings: [],
    timings: { threads: 4, import: fromCache ? 0 : 0.8, heal: fromCache ? 0 : 6.2, mesh: 0.4, repair: 0.1, total: fromCache ? 0.6 : 7.6 },
    from_cache: fromCache,
  };
}

function estimateFor(g: Geometry, frequencyHz: number): Estimate {
  const lambda = SPEED_OF_LIGHT / frequencyHz;
  const maxEdgeLam = g.max_edge_m / lambda;
  const n = g.closed ? Math.round(1.5 * g.n_triangles) : g.n_edges;
  const method = resolveMethod({ method: 'auto' } as JobConfig, n);
  const mem = method === 'mom' ? 16 * n * n : 9000 * n;
  const warnings: string[] = [];
  const mesh_ok = maxEdgeLam <= 0.15;
  if (!mesh_ok) warnings.push(`Maksimum kenar uzunluğu ${maxEdgeLam.toFixed(2)} λ; önerilen ≤ 0.1 λ. Ağ çok kaba.`);
  if (!g.closed) warnings.push('Ağ kapalı değil: MFIE/CFIE kullanılamaz, EFIE seçilecek.');
  if (mem > 12e9) warnings.push('Tahmini bellek 12 GB bütçesini aşıyor.');
  if (maxEdgeLam < 0.02) warnings.push('Ağ gereğinden sık; çözüm süresi gereksiz uzayabilir.');
  return {
    wavelength_m: lambda,
    max_edge_wavelengths: maxEdgeLam,
    n_unknowns: n,
    recommended_method: method,
    estimated_memory_bytes: Math.round(mem),
    mesh_ok,
    warnings,
  };
}

function meshEventFor(g: Geometry, frequencyHz: number): Omit<MeshEvent, 'event'> {
  return {
    n_vertices: g.n_vertices,
    n_triangles: g.n_triangles,
    n_unknowns: g.closed ? Math.round(1.5 * g.n_triangles) : g.n_edges,
    closed: g.closed,
    max_edge_wavelengths: g.max_edge_m / (SPEED_OF_LIGHT / frequencyHz),
    bbox_min: g.bbox_min,
    bbox_max: g.bbox_max,
  };
}

/* ---------------------------------------------------------------------- jobs */

function jobStatus(rec: JobRecord, now: number): Job['status'] {
  const elapsed = (now - rec.start_ms) / 1000;
  if (elapsed < 0) return 'queued';
  const last = rec.events[rec.events.length - 1];
  const lastStatus = last?.ev.event === 'status' ? last.ev.status : null;
  if (elapsed >= rec.total && lastStatus) return lastStatus;
  return 'running';
}

function jobSnapshot(rec: JobRecord, now: number): Job {
  const elapsed = (now - rec.start_ms) / 1000;
  const status = jobStatus(rec, now);
  const idx = lastIndexUpTo(rec.events, elapsed);
  let mesh_info: MeshEvent | null = null;
  let setup_info = null as Job['setup_info'];
  let progress: JobProgress | null = null;
  let error: string | null = null;
  let summary: Job['summary'] = null;
  let stage: JobProgress['stage'];
  for (let i = idx; i >= 0; i--) {
    const ev = rec.events[i].ev;
    if (ev.event === 'mesh' && !mesh_info) mesh_info = ev;
    else if (ev.event === 'setup' && !setup_info) setup_info = ev;
    else if (ev.event === 'error' && !error) error = ev.message;
    else if (ev.event === 'done' && !summary) summary = { seconds: ev.seconds, peak_memory_bytes: ev.peak_memory_bytes };
    else if (ev.event === 'stage' && !stage) stage = ev.stage;
    else if (ev.event === 'progress' && !progress) {
      progress = { stage: ev.stage, fraction: ev.fraction };
    } else if (ev.event === 'iteration' && !progress) {
      progress = {
        stage: 'solve',
        excitation: ev.excitation,
        n_excitations: ev.n_excitations,
        iteration: ev.iteration,
        residual: ev.residual,
        fraction: (ev.excitation + 1) / ev.n_excitations,
      };
    }
  }
  if (!progress && stage) progress = { stage, fraction: 0 };
  if (progress) {
    // like the real backend: `fraction` is overall progress, `stage_fraction` the one within the stage
    const stageFraction = progress.fraction ?? 0;
    progress = { ...progress, stage_fraction: stageFraction, fraction: overallFraction(progress.stage as SolverStage, stageFraction, status) };
  }
  const startedIso = elapsed >= 0 ? new Date(rec.start_ms).toISOString() : null;
  const finished = status === 'completed' || status === 'failed' || status === 'cancelled';
  return {
    id: rec.id,
    geometry_id: rec.geometry_id,
    name: rec.name,
    status,
    created_at: new Date(rec.created_ms).toISOString(),
    started_at: startedIso,
    finished_at: finished ? new Date(rec.start_ms + rec.total * 1000).toISOString() : null,
    config: rec.config,
    progress,
    mesh_info,
    setup_info,
    error,
    summary,
  };
}

function createJobRecord(
  state: State,
  geometryId: string,
  name: string,
  config: JobConfig,
  opts: { ageSec?: number; startDelaySec?: number; failAt?: { t: number; message: string } } = {},
): JobRecord {
  const g = state.geometries.get(geometryId);
  if (!g) throw new HttpError(404, `Geometri bulunamadı: ${geometryId}`);
  const mesh = meshEventFor(g.meta, config.frequency_hz);
  const { events, total } = buildTimeline({ config, mesh, failAt: opts.failAt });
  const now = Date.now();
  const ageMs = (opts.ageSec ?? 0) * 1000;
  const rec: JobRecord = {
    id: uid('j', state),
    geometry_id: geometryId,
    name,
    config,
    created_ms: now - ageMs,
    start_ms: now - ageMs + (opts.startDelaySec ?? 0.6) * 1000,
    events,
    total,
    mesh,
  };
  state.jobs.set(rec.id, rec);
  return rec;
}

function cancelJob(rec: JobRecord, now: number): void {
  const elapsed = (now - rec.start_ms) / 1000;
  if (elapsed >= rec.total || rec.cancelled_at !== undefined) return;
  const t = Math.max(0, elapsed);
  rec.events = rec.events.filter((x) => x.t <= t);
  rec.events.push({ t: t + 0.01, ev: { event: 'status', status: 'cancelled' } });
  rec.total = t + 0.01;
  rec.cancelled_at = t;
}

/* --------------------------------------------------------------------- sockets */

class MockSocket implements SocketLike {
  onopen: SocketLike['onopen'] = null;
  onmessage: SocketLike['onmessage'] = null;
  onclose: SocketLike['onclose'] = null;
  onerror: SocketLike['onerror'] = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private sent = 0;
  private closed = false;

  constructor(private state: State, private jobId: string) {
    setTimeout(() => this.start(), 30);
  }

  private start(): void {
    if (this.closed) return;
    const rec = this.state.jobs.get(this.jobId);
    if (!rec) {
      this.onerror?.({});
      this.finish();
      return;
    }
    this.onopen?.({});
    this.flush(rec);
    this.timer = setInterval(() => {
      const r = this.state.jobs.get(this.jobId);
      if (!r) return this.finish();
      this.flush(r);
    }, 100);
  }

  private flush(rec: JobRecord): void {
    const elapsed = (Date.now() - rec.start_ms) / 1000;
    const upto = lastIndexUpTo(rec.events, elapsed);
    while (this.sent <= upto && !this.closed) {
      const ev = rec.events[this.sent++].ev;
      this.onmessage?.({ data: JSON.stringify(ev) });
    }
    if (this.sent >= rec.events.length && elapsed >= rec.total) this.finish();
  }

  private finish(): void {
    if (this.closed) return;
    this.closed = true;
    if (this.timer) clearInterval(this.timer);
    this.onclose?.({});
  }

  close(): void {
    this.closed = true;
    if (this.timer) clearInterval(this.timer);
  }
}

/* -------------------------------------------------------------------- results */

function requireCompleted(state: State, id: string): { rec: JobRecord; g: GeometryRecord } {
  const rec = state.jobs.get(id);
  if (!rec) throw new HttpError(404, `İş bulunamadı: ${id}`);
  if (jobStatus(rec, Date.now()) !== 'completed') throw new HttpError(409, 'İş henüz tamamlanmadı');
  const g = state.geometries.get(rec.geometry_id);
  if (!g) throw new HttpError(404, 'Geometri silinmiş');
  return { rec, g };
}

function rcsFor(state: State, id: string, q: URLSearchParams): RcsResponse {
  const { rec, g } = requireCompleted(state, id);
  const cfg = rec.config;
  const tx = (q.get('tx') ?? 'theta') as 'theta' | 'phi';
  const rx = (q.get('rx') ?? 'theta') as 'theta' | 'phi';
  if (!cfg.excitation.polarizations.includes(tx)) throw new HttpError(422, `Bu işte '${tx}' polarizasyonu yok`);
  const info = geomInfo(g.meta);
  const f = cfg.frequency_hz;
  if (cfg.excitation.mode === 'monostatic') {
    // same slicing rules as the backend (docs/contracts/rest_api.md): φ-cut, θ-cut, both, or default
    const phis = expandAngleSpec(cfg.excitation.phi_deg);
    const thetas = expandAngleSpec(cfg.excitation.theta_deg);
    const qPhi = q.get('excitation_phi_deg') !== null ? Number(q.get('excitation_phi_deg')) : undefined;
    const qTheta = q.get('excitation_theta_deg') !== null ? Number(q.get('excitation_theta_deg')) : undefined;
    const uniq = (a: number[]) => new Set(a.map((v) => Math.round(v * 1e6))).size;
    let phiCut = qPhi;
    let thetaCut = qTheta;
    if (qPhi === undefined && qTheta === undefined) {
      if (uniq(thetas) <= 1 && uniq(phis) > 1) thetaCut = thetas[0];
      else phiCut = phis[0];
    }
    if (phiCut !== undefined && !phis.some((p) => Math.abs(p - phiCut!) < 1e-6)) throw new HttpError(422, `φ=${phiCut}° için sonuç yok`);
    if (thetaCut !== undefined && !thetas.some((t) => Math.abs(t - thetaCut!) < 1e-6)) throw new HttpError(422, `θ=${thetaCut}° için sonuç yok`);
    const th: number[] = [];
    const ph: number[] = [];
    for (const p of phis) {
      if (phiCut !== undefined && Math.abs(p - phiCut) >= 1e-6) continue;
      for (const t of thetas) {
        if (thetaCut !== undefined && Math.abs(t - thetaCut) >= 1e-6) continue;
        th.push(t);
        ph.push(p);
      }
    }
    const sigma = th.map((t, i) => modelSigma(info, f, { theta: t, phi: ph[i] }, { theta: t, phi: ph[i] }, rx, tx));
    return {
      mode: 'monostatic',
      frequency_hz: f,
      tx,
      rx,
      theta_deg: th,
      phi_deg: ph,
      sigma_m2: sigma,
      sigma_dbsm: sigma.map(toDbsm),
    };
  }
  const incs = incidenceAngles(cfg.excitation.theta_deg, cfg.excitation.phi_deg);
  const ii = Number(q.get('incidence_index') ?? 0);
  const inc = incs[ii];
  if (!inc) throw new HttpError(404, `incidence_index=${ii} geçersiz`);
  const obs = observationAngles(cfg.observation!.theta_deg, cfg.observation!.phi_deg);
  const sigma = obs.map((o) =>
    modelSigma(info, f, { theta: inc.theta_deg, phi: inc.phi_deg }, { theta: o.theta_deg, phi: o.phi_deg }, rx, tx),
  );
  return {
    mode: 'bistatic',
    incidence: { theta_deg: inc.theta_deg, phi_deg: inc.phi_deg },
    tx,
    rx,
    theta_deg: obs.map((o) => o.theta_deg),
    phi_deg: obs.map((o) => o.phi_deg),
    sigma_m2: sigma,
    sigma_dbsm: sigma.map(toDbsm),
  };
}

function currentsFor(state: State, id: string, q: URLSearchParams): CurrentsResponse {
  const { rec, g } = requireCompleted(state, id);
  const exc = expandExcitations(rec.config.excitation);
  const mode = rec.config.outputs.save_currents;
  if (mode === 'none') throw new HttpError(404, 'Bu iş için akım kaydedilmemiş');
  const available = mode === 'first' ? [0] : exc.map((e) => e.index);
  const e = Number(q.get('excitation') ?? 0);
  if (!available.includes(e)) throw new HttpError(404, `Uyarım ${e} için akım yok`);
  const ex = exc[e];
  const { magnitude, min, max } = modelCurrents(g.mesh.vertices, g.mesh.triangles, ex.theta_deg, ex.phi_deg, e + 1);
  return { excitation: e, available, magnitude, min, max };
}

function convergenceFor(state: State, id: string): ConvergenceResponse {
  const { rec } = requireCompleted(state, id);
  const exc = expandExcitations(rec.config.excitation);
  return {
    excitations: exc.map((x) => ({
      index: x.index,
      theta_deg: x.theta_deg,
      phi_deg: x.phi_deg,
      polarization: x.polarization,
      iterations: iterationsFor(x.index, exc.length),
      residuals: residualHistory(x.index, exc.length, rec.config.solver.tol),
    })),
  };
}

/* ---------------------------------------------------------------------- seed */

function seed(state: State): void {
  const sphere = addGeometry(state, generateShape('sphere', { radius: 1 }, 0.1), 'Küre r=1 m', 'generated', 'sphere', { radius: 1 }, 3 * 3600e3);
  const plate = addGeometry(state, generateShape('plate', { length: 1, width: 1 }, 0.03), 'Plaka 1×1 m', 'generated', 'plate', { length: 1, width: 1 }, 2 * 3600e3);
  addGeometry(state, generateShape('almond', { radius: 0.4, length: 2.5 }, 0.12), 'Badem 2.5 m', 'generated', 'almond', { radius: 0.4, length: 2.5 }, 3600e3);

  const base = (over: Partial<JobConfig>): JobConfig => mergeConfig({ frequency_hz: 3e8, ...over } as CreateJobRequest['config']);

  createJobRecord(
    state,
    sphere.id,
    'Küre bistatik 300 MHz',
    base({
      excitation: { mode: 'bistatic', theta_deg: 0, phi_deg: 0, polarizations: ['theta', 'phi'] },
      observation: { theta_deg: { start: 0, stop: 180, step: 1 }, phi_deg: 0 },
    }),
    { ageSec: 5400, startDelaySec: 1 },
  );
  createJobRecord(
    state,
    plate.id,
    'Plaka monostatik 1 GHz',
    base({
      frequency_hz: 1e9,
      excitation: {
        mode: 'monostatic',
        theta_deg: { start: 0, stop: 180, step: 2 },
        phi_deg: { start: 0, stop: 330, step: 30 },
        polarizations: ['theta', 'phi'],
      },
    }),
    { ageSec: 3700, startDelaySec: 1 },
  );
  createJobRecord(
    state,
    sphere.id,
    'Küre monostatik tarama',
    base({
      method: 'mlfma',
      excitation: { mode: 'monostatic', theta_deg: { start: 0, stop: 180, step: 1 }, phi_deg: 0, polarizations: ['theta', 'phi'] },
    }),
    { ageSec: 1, startDelaySec: 0.6 },
  );
  createJobRecord(
    state,
    sphere.id,
    'Büyük küre (başarısız)',
    base({ method: 'mom', frequency_hz: 2e9 }),
    { ageSec: 9000, startDelaySec: 1, failAt: { t: 4.2, message: 'Bellek yetersiz: yoğun MoM 24.1 GB gerektirir (kullanılabilir 11.4 GB). MLFMA yöntemini deneyin.' } },
  );
}

/* --------------------------------------------------------------------- router */

type Handler = (m: RegExpMatchArray, url: URL, init: RequestInit | undefined) => Promise<Response> | Response;

export function createMockTransport(): Transport {
  const state: State = { geometries: new Map(), jobs: new Map(), seq: 0 };
  seed(state);

  const routes: { method: string; re: RegExp; h: Handler }[] = [];
  const on = (method: string, pattern: string, h: Handler) =>
    routes.push({ method, re: new RegExp(`^/api${pattern}$`), h });
  const getG = (id: string) => {
    const g = state.geometries.get(id);
    if (!g) throw new HttpError(404, `Geometri bulunamadı: ${id}`);
    settle(g);
    return g;
  };
  /** like getG, but 409 (Turkish) while the geometry has no mesh yet */
  const getReadyG = (id: string) => {
    const g = getG(id);
    if (g.meta.status === 'failed') throw new HttpError(409, `Geometri işlenemedi, ağ yok: ${g.meta.error ?? 'bilinmeyen hata'}`);
    if (g.meta.status === 'processing') throw new HttpError(409, 'Geometri hâlâ işleniyor; hazır olunca tekrar deneyin');
    return g;
  };

  on('GET', '/health', () => jsonResponse({ status: 'ok', version: '0.1.0', solver: 'mock' }));
  on('GET', '/system', () =>
    jsonResponse({ cpu_count: 4, memory_total_bytes: 15.6e9, memory_available_bytes: 10.2e9 + Math.random() * 0.4e9 }),
  );

  on('GET', '/geometries', () =>
    jsonResponse(
      [...state.geometries.values()]
        .map((g) => {
          settle(g);
          return g.meta;
        })
        .sort((a, b) => b.created_at.localeCompare(a.created_at)),
    ),
  );
  on('GET', '/geometries/shapes', () => jsonResponse(SHAPES));
  on('POST', '/geometries/generate', async (_m, _u, init) => {
    const req = JSON.parse(String(init?.body)) as GenerateGeometryRequest;
    const def = SHAPES.find((s) => s.shape === req.shape);
    if (!def) throw new HttpError(422, `Bilinmeyen şekil: ${req.shape}`);
    const params: Record<string, number> = {};
    for (const p of def.params) {
      const v = req.params?.[p.name] ?? p.default;
      if (!(v > 0)) throw new HttpError(422, `${p.label} pozitif olmalı`);
      params[p.name] = v;
    }
    const mesh = req.mesh as { edge_length_m?: number; frequency_hz?: number; elements_per_wavelength?: number };
    const edge =
      mesh.edge_length_m ??
      (mesh.frequency_hz && mesh.elements_per_wavelength ? SPEED_OF_LIGHT / mesh.frequency_hz / mesh.elements_per_wavelength : NaN);
    if (!(edge > 0)) throw new HttpError(422, 'Ağ boyutu geçersiz');
    await delay(350);
    let raw: RawMesh;
    try {
      raw = generateShape(req.shape, params, edge);
    } catch (e) {
      throw new HttpError(422, (e as Error).message);
    }
    if (raw.triangles.length / 3 > 1_600_000) throw new HttpError(422, 'Mock sunucu için ağ çok büyük (> 1.6M üçgen)');
    const label = def.label;
    const first = def.params[0];
    const name = req.name || `${label} ${first.name === 'radius' ? 'r' : first.name}=${params[first.name]} m`;
    const byFreq = mesh.edge_length_m === undefined && mesh.frequency_hz !== undefined;
    return jsonResponse(addGeometry(state, raw, name, 'generated', req.shape, { ...params }, 0, byFreq ? mesh : undefined));
  });
  on('POST', '/geometries/upload', async (_m, _u, init) => {
    const form = init?.body as FormData;
    const file = form.get('file') as File | null;
    if (!file) throw new HttpError(422, 'Dosya yok');
    const scale = Number(form.get('scale') ?? 1);
    if (!(scale > 0) || !Number.isFinite(scale)) throw new HttpError(422, "scale 0'dan büyük sonlu bir sayı olmalı");
    const lower = file.name.toLowerCase();
    await delay(300);
    if (isCadFile(lower)) {
      // the mock cannot read CAD: it returns a 2 m cube (x scale) with a plausible import report
      const edge = Number(form.get('edge_length_m'));
      if (!(edge > 0) || !Number.isFinite(edge)) {
        throw new HttpError(422, 'STEP/IGES için metre cinsinden pozitif bir hedef kenar uzunluğu girin');
      }
      const makeCube = (e: number, sc: number): RawMesh => {
        try {
          return generateShape('cube', { side: 2 * sc }, e);
        } catch (err) {
          throw new HttpError(422, (err as Error).message);
        }
      };
      makeCube(edge, scale); // validate the size now (422), build again when "processing" ends
      const meta = addPendingGeometry(
        state,
        { name: String(form.get('name') || file.name.replace(/\.[^.]+$/, '')), source: 'uploaded', params: {}, filename: file.name, scale, edge_length_m: edge },
        {
          start: Date.now(),
          duration: MOCK_CAD_SECONDS * 1000,
          cad: true,
          finish: () => {
            const mesh = makeCube(edge, scale);
            const g = state.geometries.get(meta.id)!.meta;
            Object.assign(g, meshStats(mesh));
            return { mesh, extra: { cad_report: mockCadReport(file.name, scale, g) } };
          },
        },
      );
      return jsonResponse(meta);
    }
    let raw: RawMesh;
    try {
      if (lower.endsWith('.obj')) raw = parseObj(await file.text(), scale);
      else if (lower.endsWith('.stl')) raw = parseStl(await file.arrayBuffer(), scale);
      else throw new Error('Mock sunucu .obj, .stl ve (sahte) STEP/IGES okur; MSH için backend kullanın');
    } catch (e) {
      throw new HttpError(422, (e as Error).message);
    }
    return jsonResponse(addGeometry(state, raw, String(form.get('name') || file.name), 'uploaded', undefined, { filename: file.name, scale }));
  });
  on('POST', '/geometries/([^/]+)/remesh', async (m, _u, init) => {
    const rec = getG(m[1]);
    const meta = rec.meta;
    if (meta.status === 'processing') throw new HttpError(409, 'Geometri hâlâ işleniyor; bitince yeniden ağ örebilirsiniz');
    const req = JSON.parse(String(init?.body)) as RemeshRequest & { edge_length_m?: number; frequency_hz?: number; elements_per_wavelength?: number };
    const byFreq = req.edge_length_m === undefined;
    const edge = req.edge_length_m ?? (req.frequency_hz ? SPEED_OF_LIGHT / req.frequency_hz / (req.elements_per_wavelength ?? 10) : NaN);
    if (!(edge > 0) || !Number.isFinite(edge)) throw new HttpError(422, 'edge_length_m veya frequency_hz verilmeli');
    const isCad = !!meta.cad_report || isCadFile(meta.filename);
    const isGenerated = meta.source === 'generated' && !!meta.shape;
    if (!isCad && !isGenerated) throw new HttpError(422, 'Yalnızca CAD (STEP/IGES) ve üretilmiş geometriler yeniden ağlanabilir; düz ağ dosyası için dosyayı yeniden yükleyin');
    const freq = byFreq ? { mesh_frequency_hz: req.frequency_hz ?? null, elements_per_wavelength: req.elements_per_wavelength ?? 10 } : { mesh_frequency_hz: null, elements_per_wavelength: null };
    const build = (): RawMesh => {
      try {
        return isCad ? generateShape('cube', { side: 2 * (meta.scale ?? 1) }, edge) : generateShape(meta.shape!, meta.params as Record<string, number>, edge);
      } catch (err) {
        throw new Error((err as Error).message);
      }
    };
    rec.pending = {
      start: Date.now(),
      duration: (isCad ? MOCK_REMESH_SECONDS : MOCK_REMESH_SECONDS / 2) * 1000,
      cad: isCad,
      finish: () => {
        const mesh = build();
        const extra: Partial<Geometry> = { ...freq, ...(isCad ? { edge_length_m: edge } : {}) };
        if (isCad) {
          const g = { ...meta, ...meshStats(mesh) } as Geometry;
          extra.cad_report = mockCadReport(meta.filename ?? 'model.step', meta.scale ?? 1, g, true);
        }
        return { mesh, extra };
      },
    };
    settle(rec);
    return jsonResponse(rec.meta);
  });
  on('GET', '/geometries/([^/]+)/mesh\\.bin', (m) => {
    const { mesh } = getReadyG(m[1]);
    const nv = mesh.vertices.length / 3;
    const nt = mesh.triangles.length / 3;
    const buf = new ArrayBuffer(8 + nv * 12 + nt * 12);
    const dv = new DataView(buf);
    dv.setUint32(0, nv, true);
    dv.setUint32(4, nt, true);
    new Float32Array(buf, 8, nv * 3).set(mesh.vertices);
    new Uint32Array(buf, 8 + nv * 12, nt * 3).set(mesh.triangles);
    return new Response(buf, { status: 200, headers: { 'Content-Type': 'application/octet-stream' } });
  });
  on('GET', '/geometries/([^/]+)/mesh', (m) => {
    const { mesh } = getReadyG(m[1]);
    return jsonResponse({ vertices: Array.from(mesh.vertices), triangles: Array.from(mesh.triangles) });
  });
  on('GET', '/geometries/([^/]+)/estimate', (m, u) => {
    const f = Number(u.searchParams.get('frequency_hz'));
    if (!(f > 0)) throw new HttpError(422, 'frequency_hz pozitif olmalı');
    return jsonResponse(estimateFor(getReadyG(m[1]).meta, f));
  });
  on('GET', '/geometries/([^/]+)', (m) => jsonResponse(getG(m[1]).meta));
  on('DELETE', '/geometries/([^/]+)', (m) => {
    getG(m[1]);
    state.geometries.delete(m[1]);
    return jsonResponse({ ok: true });
  });

  on('GET', '/jobs', () =>
    jsonResponse(
      [...state.jobs.values()].sort((a, b) => b.created_ms - a.created_ms).map((r) => jobSnapshot(r, Date.now())),
    ),
  );
  on('POST', '/jobs', async (_m, _u, init) => {
    const req = JSON.parse(String(init?.body)) as CreateJobRequest;
    const g = getReadyG(req.geometry_id);
    if (!(req.config?.frequency_hz > 0)) throw new HttpError(422, 'frequency_hz pozitif olmalı');
    const cfg = mergeConfig(req.config);
    if (cfg.excitation.polarizations.length === 0) throw new HttpError(422, 'En az bir polarizasyon seçin');
    if (cfg.solver.type === 'direct' && resolveMethod(cfg, g.meta.n_triangles * 1.5) !== 'mom')
      throw new HttpError(422, "'direct' çözücü yalnızca MoM ile kullanılabilir");
    await delay(150);
    const rec = createJobRecord(state, req.geometry_id, req.name || `${g.meta.name} analizi`, cfg);
    return jsonResponse(jobSnapshot(rec, Date.now()));
  });
  on('GET', '/jobs/([^/]+)/results/rcs/all', (m) => {
    const { rec } = requireCompleted(state, m[1]);
    const series: Record<string, { sigma_dbsm: number[] }> = {};
    let theta: number[] = [];
    let phi: number[] = [];
    for (const tx of rec.config.excitation.polarizations) {
      for (const rx of ['theta', 'phi'] as const) {
        const r = rcsFor(state, m[1], new URLSearchParams({ tx, rx }));
        theta = r.theta_deg;
        phi = r.phi_deg;
        series[`${rx}_${tx}`] = { sigma_dbsm: r.sigma_dbsm };
      }
    }
    return jsonResponse({ mode: rec.config.excitation.mode, theta_deg: theta, phi_deg: phi, series });
  });
  on('GET', '/jobs/([^/]+)/results/rcs', (m, u) => jsonResponse(rcsFor(state, m[1], u.searchParams)));
  on('GET', '/jobs/([^/]+)/results/currents', (m, u) => jsonResponse(currentsFor(state, m[1], u.searchParams)));
  on('GET', '/jobs/([^/]+)/results/convergence', (m) => jsonResponse(convergenceFor(state, m[1])));
  on('GET', '/jobs/([^/]+)/results/download', (m) => {
    requireCompleted(state, m[1]);
    return new Response(new Blob(['\x89HDF\r\n\x1a\n mock result']), {
      status: 200,
      headers: { 'Content-Type': 'application/x-hdf5', 'Content-Disposition': `attachment; filename="${m[1]}.h5"` },
    });
  });
  on('GET', '/jobs/([^/]+)', (m) => {
    const rec = state.jobs.get(m[1]);
    if (!rec) throw new HttpError(404, `İş bulunamadı: ${m[1]}`);
    return jsonResponse(jobSnapshot(rec, Date.now()));
  });
  on('DELETE', '/jobs/([^/]+)', (m) => {
    const rec = state.jobs.get(m[1]);
    if (!rec) throw new HttpError(404, `İş bulunamadı: ${m[1]}`);
    if (jobStatus(rec, Date.now()) === 'running' || jobStatus(rec, Date.now()) === 'queued') cancelJob(rec, Date.now());
    else state.jobs.delete(m[1]);
    return jsonResponse({ ok: true });
  });

  on('GET', '/reference/mie/sweep', (_m, u) => {
    const a = Number(u.searchParams.get('radius_m'));
    const f0 = Number(u.searchParams.get('f_start'));
    const f1 = Number(u.searchParams.get('f_stop'));
    const n = Math.min(2000, Number(u.searchParams.get('n') ?? 200));
    const frequency_hz = Array.from({ length: n }, (_, i) => f0 + ((f1 - f0) * i) / Math.max(1, n - 1));
    const sigma = frequency_hz.map((f) => mieMonostatic(a, f));
    return jsonResponse({
      frequency_hz,
      ka: frequency_hz.map((f) => (2 * Math.PI * f * a) / SPEED_OF_LIGHT),
      sigma_dbsm: sigma.map(toDbsm),
    });
  });
  on('GET', '/reference/mie', (_m, u) => {
    const a = Number(u.searchParams.get('radius_m'));
    const f = Number(u.searchParams.get('frequency_hz'));
    if (!(a > 0) || !(f > 0)) throw new HttpError(422, 'radius_m ve frequency_hz pozitif olmalı');
    if (u.searchParams.get('mode') === 'bistatic') {
      const phi = Number(u.searchParams.get('phi_deg') ?? 0);
      const t0 = Number(u.searchParams.get('theta_start') ?? 0);
      const t1 = Number(u.searchParams.get('theta_stop') ?? 180);
      const dt = Number(u.searchParams.get('theta_step') ?? 1);
      if (!(dt > 0)) throw new HttpError(422, 'theta_step pozitif olmalı');
      const theta: number[] = [];
      for (let i = 0; t0 + i * dt <= t1 + 1e-9; i++) theta.push(Math.round((t0 + i * dt) * 1e9) / 1e9);
      const c2 = Math.cos((phi * Math.PI) / 180) ** 2;
      const vals = theta.map((t) => mieBistatic(a, f, t));
      return jsonResponse({
        theta_deg: theta,
        sigma_theta_theta_dbsm: vals.map((v) => toDbsm(v.sigma_tt * c2)),
        sigma_phi_phi_dbsm: vals.map((v) => toDbsm(v.sigma_pp * c2)),
      });
    }
    const s = mieMonostatic(a, f);
    return jsonResponse({ sigma_m2: s, sigma_dbsm: toDbsm(s) });
  });

  const mockFetch: Transport['fetch'] = async (input, init) => {
    const url = new URL(input, 'http://mock.local');
    const method = (init?.method ?? 'GET').toUpperCase();
    await delay(25 + Math.random() * 40);
    for (const r of routes) {
      if (r.method !== method) continue;
      const m = url.pathname.match(r.re);
      if (!m) continue;
      try {
        return await r.h(m, url, init);
      } catch (e) {
        if (e instanceof HttpError) return jsonResponse({ detail: e.message }, e.status);
        return jsonResponse({ detail: `Mock hata: ${(e as Error).message}` }, 500);
      }
    }
    return jsonResponse({ detail: `Bulunamadı: ${method} ${url.pathname}` }, 404);
  };

  const createSocket: Transport['createSocket'] = (url) => {
    const m = url.match(/\/api\/jobs\/([^/]+)\/events/);
    return new MockSocket(state, decodeURIComponent(m?.[1] ?? ''));
  };

  /** multipart upload with simulated progress ticks */
  const upload: NonNullable<Transport['upload']> = async (input, form, onProgress) => {
    const total = (form.get('file') as File | null)?.size ?? 0;
    for (let i = 1; i <= 4; i++) {
      await delay(60);
      onProgress(Math.round((total * i) / 4), total);
    }
    return mockFetch(input, { method: 'POST', body: form });
  };

  return { fetch: mockFetch, createSocket, upload };
}

