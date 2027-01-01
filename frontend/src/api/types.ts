/**
 * Types mirroring docs/contracts/rest_api.md and docs/contracts/solver_cli.md.
 * Angles are degrees, lengths meters, frequencies Hz, RCS in m^2 / dBsm.
 */

export type GeometrySource = 'generated' | 'uploaded';

export interface CadHole {
  edges: number;
  perimeter_m: number;
}

export type GeometryStatus = 'processing' | 'ready' | 'failed';

/** Background processing progress of a geometry (CAD import / re-mesh, mesh inspection). */
export interface GeometryProgress {
  /** queued | import | heal | mesh | repair | stats | done | failed */
  stage: string;
  message: string;
  /** overall progress in [0, 1] */
  fraction: number;
  /** healing attempt k of n (stage "heal") */
  attempt?: number | null;
  n_attempts?: number | null;
}

/** Wall-clock seconds per stage of a CAD import / re-mesh. */
export interface CadTimings {
  threads?: number;
  import?: number;
  heal?: number;
  mesh?: number;
  repair?: number;
  write?: number;
  stats?: number;
  total?: number;
}

export interface CadAttempt {
  /** healing tolerance in mm (null: plain import without healing) */
  tol_mm: number | null;
  ok: boolean;
  error?: string;
  boundary_edges?: number;
  boundary_edges_raw?: number;
  filled_holes?: number;
  non_manifold_edges?: number;
  closed?: boolean;
  n_triangles?: number;
  seconds?: number;
}

/** Result of the STEP/IGES import (healing, fusion, hole filling); `warnings` are Turkish UI strings. */
export interface CadReport {
  format: 'STEP' | 'IGES';
  units_note: string;
  scale: number;
  model_diagonal_m: number;
  n_solids: number;
  n_faces: number;
  healed: boolean;
  tolerance_mm: number | null;
  attempts: CadAttempt[];
  n_filled_holes: number;
  filled_holes: CadHole[];
  max_filled_perimeter_m: number;
  n_remaining_holes: number;
  remaining_holes: CadHole[];
  remaining_boundary_edges: number;
  non_manifold_edges: number;
  closed: boolean;
  fused_solids: number;
  seconds: number;
  warnings: string[];
  /** per-stage timings (newer backends) */
  timings?: CadTimings;
  /** true when the cached healed shape was re-meshed (no healing ladder) */
  from_cache?: boolean;
}

/** POST /geometries/{id}/remesh body: edge length OR frequency + elements per wavelength. */
export type RemeshRequest = (
  | { edge_length_m: number }
  | { frequency_hz: number; elements_per_wavelength: number }
) & {
  /** CAD: ignore the cached healed shape and run the healing ladder again */
  reheal?: boolean;
  heal?: boolean;
  scale?: number;
};

export interface Geometry {
  id: string;
  name: string;
  source: GeometrySource;
  created_at: string;
  n_vertices: number;
  n_triangles: number;
  n_edges: number;
  closed: boolean;
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  max_edge_m: number;
  mean_edge_m: number;
  params: Record<string, unknown> & { shape?: string };
  /** The real backend additionally reports the shape name (and a few mesh stats) at top level. */
  shape?: string;
  min_edge_m?: number;
  /** frequency / elements-per-wavelength the mesh was generated for (null: edge-length mesh or upload; absent on old backends) */
  mesh_frequency_hz?: number | null;
  elements_per_wavelength?: number | null;
  n_boundary_edges?: number;
  non_manifold_edges?: number;
  scale?: number;
  /** target edge length of a CAD upload (metres) */
  edge_length_m?: number | null;
  filename?: string;
  /** STEP/IGES import report; null/absent for other geometries */
  cad_report?: CadReport | null;
  /** background processing state; absent on old backends (= ready). While processing the mesh stats are 0. */
  status?: GeometryStatus;
  progress?: GeometryProgress | null;
  /** Turkish failure reason when status is "failed" */
  error?: string | null;
}

export interface ShapeParamDef {
  name: string;
  label: string;
  unit?: string;
  default: number;
  min?: number;
  max?: number;
}

export interface ShapeDef {
  shape: string;
  label: string;
  params: ShapeParamDef[];
}

export type MeshSpec =
  | { edge_length_m: number }
  | { frequency_hz: number; elements_per_wavelength: number };

export interface GenerateGeometryRequest {
  shape: string;
  params: Record<string, number>;
  mesh: MeshSpec;
  name?: string;
}

export interface MeshData {
  vertices: Float32Array;
  triangles: Uint32Array;
}

export interface MeshJson {
  vertices: number[];
  triangles: number[];
}

export interface Estimate {
  wavelength_m: number;
  max_edge_wavelengths: number;
  n_unknowns: number;
  recommended_method: 'mom' | 'mlfma';
  estimated_memory_bytes: number;
  mesh_ok: boolean;
  warnings: string[];
}

/* ---------------------------------------------------------------- job config */

export type AngleSpec = number | number[] | { start: number; stop: number; step: number };

export type FormulationType = 'auto' | 'EFIE' | 'MFIE' | 'CFIE';
export type MethodType = 'auto' | 'mom' | 'mlfma';
export type SolverType = 'auto' | 'gmres' | 'fgmres' | 'bicgstab' | 'direct';
export type PreconditionerType = 'auto' | 'none' | 'block_jacobi' | 'ilu0' | 'sai';
export type ExcitationMode = 'monostatic' | 'bistatic';
export type Polarization = 'theta' | 'phi';
export type SaveCurrents = 'none' | 'first' | 'all';

export interface JobConfig {
  frequency_hz: number;
  formulation: { type: FormulationType; alpha: number };
  method: MethodType;
  mlfma: { digits: number; leaf_box_wavelengths: number; near_field_precision?: 'single' | 'double' };
  solver: {
    type: SolverType;
    restart: number;
    tol: number;
    max_iter: number;
    preconditioner: PreconditionerType;
  };
  excitation: {
    mode: ExcitationMode;
    theta_deg: AngleSpec;
    phi_deg: AngleSpec;
    polarizations: Polarization[];
  };
  observation?: {
    theta_deg: AngleSpec;
    phi_deg: AngleSpec;
  };
  outputs: { save_currents: SaveCurrents; save_coefficients: boolean };
}

/* -------------------------------------------------------------- solver events */

export type SolverStage = 'mesh' | 'fill' | 'precondition' | 'solve' | 'farfield' | 'write';

export interface MeshEvent {
  event: 'mesh';
  n_vertices: number;
  n_triangles: number;
  n_unknowns: number;
  closed: boolean;
  max_edge_wavelengths: number;
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
}

export interface SetupEvent {
  event: 'setup';
  method: 'mom' | 'mlfma';
  formulation: 'EFIE' | 'MFIE' | 'CFIE';
  levels?: number;
  memory_bytes: number;
}

export type JobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export type SolverEvent =
  | { event: 'start'; version: string; threads: number }
  | MeshEvent
  | SetupEvent
  | { event: 'stage'; stage: Exclude<SolverStage, 'mesh'>; message?: string }
  | { event: 'progress'; stage: SolverStage; fraction: number }
  | { event: 'iteration'; excitation: number; n_excitations: number; iteration: number; residual: number }
  | {
      event: 'excitation_done';
      excitation: number;
      n_excitations: number;
      iterations: number;
      residual: number;
      seconds: number;
    }
  | { event: 'done'; output: string; seconds: number; peak_memory_bytes: number }
  | { event: 'error'; message: string }
  | { event: 'status'; status: JobStatus; error?: string };

/* ---------------------------------------------------------------------- jobs */

export interface JobProgress {
  /** the backend also reports "queued" before the solver starts and "done" at the end */
  stage?: SolverStage | 'queued' | 'done';
  /** OVERALL progress 0..1 (monotonic) as computed by the backend */
  fraction?: number;
  /** progress inside the current stage (optional) */
  stage_fraction?: number | null;
  excitation?: number;
  n_excitations?: number;
  iteration?: number;
  residual?: number;
}

export interface Job {
  id: string;
  geometry_id: string;
  name: string;
  status: JobStatus;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  config: JobConfig;
  progress: JobProgress | null;
  mesh_info: MeshEvent | null;
  setup_info: SetupEvent | null;
  error: string | null;
  summary: { seconds: number; peak_memory_bytes: number } | null;
  /** completed jobs: what the reader of the result has to know (empty: nothing) */
  warnings?: ResultWarning[];
}

export type ResultWarning =
  | {
      code: 'not_converged';
      count: number;
      total: number;
      tolerance: number;
      worst_residual: number | null;
      /** the surest next step; jobs checked by an earlier version have none */
      advice?: 'mesh' | 'direct' | 'auto_precond' | 'max_iter';
      indices: number[];
      excitations: { index: number; theta_deg: number; phi_deg: number; polarization: Polarization; residual: number | null }[];
    }
  | { code: 'mesh_coarse'; max_edge_wavelengths: number; limit: number }
  | { code: 'open_mesh'; boundary_edges: number }
  | { code: 'sensitive' }
  | { code: 'mock_solver' }
  | { code: 'check_failed' };

export interface CreateJobRequest {
  geometry_id: string;
  name?: string;
  config: Partial<JobConfig> & { frequency_hz: number };
}

/* ------------------------------------------------------------------- results */

export type RcsPol = 'theta' | 'phi';

export interface RcsMonostatic {
  mode: 'monostatic';
  frequency_hz: number;
  /** cut applied by the backend (null: that angle did not restrict the set) */
  excitation_phi_deg?: number | null;
  excitation_theta_deg?: number | null;
  tx: RcsPol;
  rx: RcsPol;
  theta_deg: number[];
  phi_deg: number[];
  sigma_m2: number[];
  sigma_dbsm: number[];
  /** positions of the samples whose excitation did not reach the solver tolerance */
  unconverged?: number[];
}

export interface RcsBistatic {
  mode: 'bistatic';
  incidence: { theta_deg: number; phi_deg: number };
  tx: RcsPol;
  rx: RcsPol;
  theta_deg: number[];
  phi_deg: number[];
  sigma_m2: number[];
  sigma_dbsm: number[];
  unconverged?: number[];
}

export type RcsResponse = RcsMonostatic | RcsBistatic;

export interface CurrentsResponse {
  excitation: number;
  available: number[];
  magnitude: number[];
  min: number;
  max: number;
  real?: number[];
  imag?: number[];
}

export interface ConvergenceExcitation {
  index: number;
  theta_deg: number;
  phi_deg: number;
  polarization: Polarization;
  iterations: number;
  residuals: number[];
}

export interface ConvergenceResponse {
  excitations: ConvergenceExcitation[];
}

export interface MieMonostatic {
  sigma_m2: number;
  sigma_dbsm: number;
}

export interface MieBistatic {
  theta_deg: number[];
  sigma_theta_theta_dbsm: number[];
  sigma_phi_phi_dbsm: number[];
}

/* -------------------------------------------------------------------- system */

export interface Health {
  status: 'ok' | string;
  version: string;
  solver: 'real' | 'mock' | 'none';
}

export interface SystemInfo {
  cpu_count: number;
  memory_total_bytes: number;
  memory_available_bytes: number;
}

/* ------------------------------------------------------------- datasets (TRUBA shards) */

export interface DatasetFile {
  path: string;
  root: string;
  name: string;
  size_bytes: number;
  modified: number;
  n_designs?: number;
}

export interface DatasetCatalogStatus {
  scanning: boolean;
  scanned_at: number | null;
  scan_seconds: number | null;
  progress: { dirs: number; files: number; opened: number };
  n_other_h5: number;
  /** unreadable files of the scan: {path, error} (older backends: plain strings) */
  errors: (string | { path?: string; error?: string })[];
}

export interface ModelRun {
  path: string;
  root: string;
  name: string;
}

export interface DatasetList {
  roots: { path: string; exists: boolean }[];
  files: DatasetFile[];
  model_roots: { path: string; exists: boolean }[];
  models: ModelRun[];
  catalog?: DatasetCatalogStatus;
}

export interface DatasetImported {
  id: string;
  freq_index: number | null;
  kind: 'data' | 'model';
}

export interface DatasetDesign {
  id: string;
  file: string;
  split: string;
  n_unknowns: number;
  solver_method: string;
  params: Record<string, number>;
  frequencies_hz: number[];
  /** nominal frequency grid of the file (a design may be solved at its own, jittered frequencies) */
  grid_frequencies_hz?: number[];
  n_excitations: number;
  n_current_excitations: number;
  imported: DatasetImported[];
}

export interface CatalogDesign extends DatasetDesign {
  file_name: string;
}

export interface DatasetCatalog extends DatasetCatalogStatus {
  designs: CatalogDesign[];
  n_files: number;
  models: ModelRun[];
}

export interface DatasetImportRequest {
  file: string;
  designs: string[];
  freq_indices?: number[] | null;
  model?: string | null;
}

export interface DatasetImportedJob {
  id: string;
  name: string;
  design: string;
  frequency_hz: number;
  kind: 'data' | 'model';
  created: boolean;
}
