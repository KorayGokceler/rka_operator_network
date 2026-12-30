/**
 * Training page API ("Model eğitimi"): types, requests and React Query hooks of /api/training/* and
 * /api/system/usage. Kept in its own module so the shared api files only gain a two-line export.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiJson, apiJsonBody } from './client';

/* -------------------------------------------------------------------- types */

export type RunStatus =
  | 'starting'
  | 'staging'
  | 'preparing'
  | 'training'
  | 'evaluating'
  | 'stopping'
  | 'finished'
  | 'stopped'
  | 'failed'
  | 'stale'
  | 'unknown';

export type Flat = Record<string, unknown>;
export type NestedConfig = Record<string, unknown>;

export interface GpuUsage {
  index: number;
  name: string;
  util_percent: number | null;
  memory_used_bytes: number | null;
  memory_total_bytes: number | null;
  temperature_c: number | null;
  power_w: number | null;
  power_limit_w: number | null;
}

export interface UsageSample {
  t: number;
  cpu: number | null;
  mem: number | null;
  gpu: (number | null)[];
  gpu_mem: (number | null)[];
}

export interface SystemUsage {
  t: number;
  cpu_percent: number | null;
  per_core_percent: number[];
  cpu_count: number;
  load_avg: number[] | null;
  memory: { total_bytes: number | null; available_bytes: number | null; used_bytes: number | null };
  gpus: GpuUsage[];
  gpu_source: string | null;
  interval_s: number;
  history: UsageSample[];
}

export interface HardwareGpu {
  index: number;
  name: string;
  memory_total_bytes: number | null;
  memory_free_bytes: number | null;
  bf16: boolean;
}

export interface Hardware {
  gpus: HardwareGpu[];
  cpu_count: number;
  ram_total_bytes: number | null;
  ram_available_bytes: number | null;
  colab: boolean;
  stage_dir: string;
  stage_free_bytes: number | null;
  cache_dir: string;
  cache_free_bytes: number | null;
  threads: number;
  default_device: 'cpu' | 'gpu';
}

export interface PresetInfo {
  id: string;
  label: string;
  description: string;
  variants: string[];
  /** belongs to an earlier study: valid for its runs, not offered for new ones */
  hidden?: boolean;
}

export interface TrainingFile {
  path: string;
  root: string;
  name: string;
  folder: string;
  size_bytes: number;
  modified: number;
  n_designs: number;
  splits: Record<string, number>;
  n_rwg: number | null;
  frequencies_hz: number[];
  n_current_excitations: number | null;
  on_drive: boolean;
  /** one-file dataset made on the cluster (datagen pack / subset); subset: the selection it was cut with */
  pack?: {
    sources: number;
    created: string;
    splits: Record<string, number>;
    subset: Record<string, unknown> | null;
  } | null;
}

export interface TrainingOptions {
  presets: PresetInfo[];
  config_files: string[];
  hardware: Hardware;
  files: TrainingFile[];
  dataset_roots: string[];
  model_root: string;
  model_root_listed: boolean;
  max_active: number;
  warnings: string[];
  catalog: { scanning: boolean; scanned_at: number | null };
  section_titles: Record<string, string>;
}

export interface SchemaEntry {
  key: string;
  section: string;
  type: 'bool' | 'int' | 'float' | 'str' | 'list' | 'dict' | 'any';
  nullable: boolean;
  choices: unknown[] | null;
  min: number | null;
  max: number | null;
  read_only: boolean;
  help: string;
}

export interface PresetConfig {
  preset: string;
  variant: string | null;
  device: 'cpu' | 'gpu';
  base_file: string;
  config: NestedConfig;
  flat: Flat;
  schema: SchemaEntry[];
  section_titles: Record<string, string>;
}

export interface ModelSize {
  n_params: number | null;
  weights_bytes: number | null;
  train_state_bytes: number | null;
  error: string | null;
}

export interface DatasetFacts {
  n_designs: number;
  splits: Record<string, number>;
  n_rwg_max: number | null;
  n_rwg_median: number | null;
  frequencies_hz: number[];
  n_freq: number | null;
  n_current_excitations: number | null;
}

export interface StagingFile {
  src: string;
  dst: string;
  size: number | null;
  copy: boolean;
  staged: boolean;
}

export interface StagingPlan {
  needed: boolean;
  stage_dir: string;
  files: StagingFile[];
  bytes_to_copy: number;
  bytes_total: number;
  free_bytes: number | null;
  ok: boolean;
  message: string | null;
  dataset?: DatasetFacts;
}

export interface ProbeTrial {
  batch: number;
  n_exc: number;
  exc_chunk: number;
  grad_checkpoint: boolean;
  peak_bytes: number | null;
  oom: boolean;
  fits?: boolean;
  seconds_per_step?: number;
  timing?: boolean;
}

export interface ProbeResult {
  ok: boolean;
  error?: string;
  device: string;
  device_name?: string;
  bf16?: boolean | null;
  batch_size?: number;
  n_exc_per_item?: number;
  exc_chunk?: number;
  grad_checkpoint?: boolean;
  seconds_per_step?: number;
  peak_bytes?: number | null;
  free_bytes?: number;
  total_bytes?: number;
  budget_bytes?: number;
  trials: ProbeTrial[];
  n_params?: number;
  prep_seconds?: number;
}

export interface Tuned {
  values: Flat;
  reasons: Record<string, string>;
  runtime: { threads: number };
  notes: string[];
  method: 'analytic' | 'probe';
  estimate: { peak_bytes?: number | null; steps_per_s?: number; train_seconds?: number };
  probe: ProbeResult | null;
  hardware: Hardware;
  dataset: DatasetFacts;
}

export interface AutotuneResponse {
  status: 'done' | 'running';
  tuned?: Tuned;
  probe_id?: string;
  staging: StagingPlan;
}

export interface ProbeStatus {
  id: string;
  status: 'running' | 'done' | 'failed' | 'lost';
  progress: { t: number; msg: string; fraction: number }[];
  fraction: number;
  message: string;
  result: ProbeResult | null;
  error: string | null;
  tuned?: Tuned;
}

export interface EvalSplit {
  rms_db?: number;
  rms_db_all?: number;
  sector_err_db?: number;
  spearman?: number;
  coef_rel_l2?: number;
  coef_rel_l2_median?: number;
  coef_rel_l2_p90?: number;
  coef_rel_l2_pooled?: number;
  coef_rel_l2_per_frequency?: Record<string, number>;
  per_frequency_rms_db?: Record<string, number>;
  n_items?: number;
  n_exc?: number;
}

export interface EvalResult {
  checkpoint?: string;
  splits: Record<string, EvalSplit>;
  seconds?: number;
  finished?: boolean;
  error?: string;
}

export interface RunSummary {
  id: string;
  name: string;
  path: string;
  root: string | null;
  status: RunStatus;
  source: 'ui' | 'external';
  can_stop: boolean;
  can_resume: boolean;
  error: string | null;
  updated: number | null;
  phase: {
    copied_bytes?: number;
    total_bytes?: number;
    files_done?: number;
    files_total?: number;
    file?: string;
    split?: string;
    split_index?: number;
    n_splits?: number;
    message?: string;
  };
  device_used: string | null;
  precision: string | null;
  preset: string | null;
  variant: string | null;
  device: string | null;
  created: number | null;
  step: number;
  total_steps: number | null;
  epoch: number | null;
  last_train_loss: number | null;
  last_val_loss: number | null;
  monitor: string;
  best: { score: number; monitor: string; path: string | null; step: number | null } | null;
  steps_per_s: number | null;
  eta_s: number | null;
  elapsed_s: number | null;
  checkpoints: string[];
  has_checkpoint: boolean;
  in_model_list: boolean;
  eval: EvalResult | null;
  metrics_source: string | null;
  config: {
    max_steps?: number;
    batch_size?: number;
    lr?: number;
    token_budget?: number | null;
    train_freq_indices?: number[] | null;
    shards?: string[] | string;
    backbone?: string;
    ema_decay?: number;
    coef_weight?: number;
  };
}

export interface CurveColumns {
  step: number[];
  t: (number | null)[];
  series: Record<string, (number | null)[]>;
}

export interface RunMetrics {
  id: string;
  source: string | null;
  train: CurveColumns;
  val: CurveColumns;
  lr: { step: number[]; value: number[] };
  run: RunSummary;
}

export interface RunConfig {
  id: string;
  config: NestedConfig | null;
  baseline: NestedConfig | null;
  diff: { key: string; value: unknown; baseline: unknown }[];
  preset: string | null;
  variant: string | null;
  device: string | null;
  shards: string[] | null;
  time_budget_s: number | null;
  autotune: (Partial<Tuned> & { values?: Flat; reasons?: Record<string, string> }) | null;
}

export interface StartRunRequest {
  name?: string;
  preset: string;
  variant?: string | null;
  device: 'auto' | 'cpu' | 'gpu';
  shards: string[];
  config?: NestedConfig;
  held_out_freqs?: number[];
  autotune?: unknown;
  threads?: number;
  time_budget_h?: number | null;
  eval_currents?: boolean;
  eval_max_exc?: number | null;
  copied_from?: string | null;
}

export interface AutotuneRequest {
  shards: string[];
  preset: string;
  variant?: string | null;
  device: 'auto' | 'cpu' | 'gpu';
  config?: NestedConfig;
  held_out_freqs?: number[];
  time_budget_h?: number | null;
  probe?: boolean;
  probe_id?: string | null;
}

/* -------------------------------------------------------------------- requests */

const enc = encodeURIComponent;

export const getSystemUsage = () => apiJson<SystemUsage>('/system/usage');
export const getTrainingOptions = () => apiJson<TrainingOptions>('/training/options');
export const getPresetConfig = (preset: string, device: string, variant?: string | null) =>
  apiJson<PresetConfig>('/training/config', undefined, { preset, device, variant: variant || undefined });
export const getModelSize = (model: NestedConfig) =>
  apiJson<ModelSize>('/training/model-size', apiJsonBody('POST', { model }));
export const getStagingPlan = (shards: string[]) =>
  apiJson<StagingPlan>('/training/staging', apiJsonBody('POST', { shards }));
export const runAutotune = (req: AutotuneRequest) =>
  apiJson<AutotuneResponse>('/training/autotune', apiJsonBody('POST', req));
export const getProbe = (id: string) => apiJson<ProbeStatus>(`/training/autotune/${enc(id)}`);
export const cancelProbe = (id: string) =>
  apiJson<{ ok: boolean }>(`/training/autotune/${enc(id)}`, { method: 'DELETE' });
export const listRuns = () =>
  apiJson<{ runs: RunSummary[]; model_root: string; max_active: number }>('/training/runs');
export const startRun = (req: StartRunRequest) => apiJson<RunSummary>('/training/runs', apiJsonBody('POST', req));
export const getRunMetrics = (id: string) => apiJson<RunMetrics>(`/training/runs/${enc(id)}/metrics`);
export const getRunLog = (id: string, lines = 300) =>
  apiJson<{ id: string; lines: string[]; exists: boolean }>(`/training/runs/${enc(id)}/log`, undefined, { lines });
export const getRunConfig = (id: string) => apiJson<RunConfig>(`/training/runs/${enc(id)}/config`);
export const stopRun = (id: string) => apiJson<RunSummary>(`/training/runs/${enc(id)}/stop`, { method: 'POST' });
export const resumeRun = (id: string, maxSteps?: number | null) =>
  apiJson<RunSummary>(`/training/runs/${enc(id)}/resume`, apiJsonBody('POST', { max_steps: maxSteps ?? null }));

/* -------------------------------------------------------------------- hooks */

export const ACTIVE_STATUSES: RunStatus[] = ['starting', 'staging', 'preparing', 'training', 'evaluating', 'stopping'];
export const isActive = (s: RunStatus | undefined | null) => !!s && ACTIVE_STATUSES.includes(s);

export const tk = {
  usage: ['training', 'usage'] as const,
  options: ['training', 'options'] as const,
  preset: (p: string, d: string, v?: string | null) => ['training', 'preset', p, d, v ?? ''] as const,
  runs: ['training', 'runs'] as const,
  metrics: (id: string) => ['training', 'metrics', id] as const,
  log: (id: string) => ['training', 'log', id] as const,
  runConfig: (id: string) => ['training', 'runConfig', id] as const,
  probe: (id: string) => ['training', 'probe', id] as const,
};

/** ~2 s while the page is visible (React Query pauses interval refetches in background tabs). */
export const useSystemUsage = (intervalMs = 2000) =>
  useQuery({
    queryKey: tk.usage,
    queryFn: getSystemUsage,
    refetchInterval: intervalMs,
    retry: 0,
    meta: { silent: true },
  });

export const useTrainingOptions = () =>
  useQuery({ queryKey: tk.options, queryFn: getTrainingOptions, staleTime: 10000, refetchInterval: 30000 });

export const usePresetConfig = (preset: string, device: string, variant?: string | null) =>
  useQuery({
    queryKey: tk.preset(preset, device, variant),
    queryFn: () => getPresetConfig(preset, device, variant),
    enabled: !!preset && !!device,
    staleTime: Infinity,
  });

/** Run list: fast poll while a run is active, slow otherwise. */
export const useRuns = () =>
  useQuery({
    queryKey: tk.runs,
    queryFn: listRuns,
    refetchInterval: (q) => {
      const d = q.state.data as { runs: RunSummary[] } | undefined;
      return d?.runs.some((r) => isActive(r.status)) ? 2000 : 10000;
    },
  });

export const useRunMetrics = (id: string | null, active: boolean) =>
  useQuery({
    queryKey: tk.metrics(id ?? ''),
    queryFn: () => getRunMetrics(id!),
    enabled: !!id,
    refetchInterval: active ? 2000 : false,
  });

export const useRunLog = (id: string | null, active: boolean, enabled: boolean) =>
  useQuery({
    queryKey: tk.log(id ?? ''),
    queryFn: () => getRunLog(id!),
    enabled: !!id && enabled,
    refetchInterval: active ? 3000 : false,
    meta: { silent: true },
  });

export const useRunConfig = (id: string | null) =>
  useQuery({ queryKey: tk.runConfig(id ?? ''), queryFn: () => getRunConfig(id!), enabled: !!id });

export const useProbe = (id: string | null) =>
  useQuery({
    queryKey: tk.probe(id ?? ''),
    queryFn: () => getProbe(id!),
    enabled: !!id,
    refetchInterval: (q) => ((q.state.data as ProbeStatus | undefined)?.status === 'running' || !q.state.data ? 1000 : false),
  });

export function useStartRun() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: StartRunRequest) => startRun(req),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: tk.runs });
      void qc.invalidateQueries({ queryKey: ['datasets'] });
    },
  });
}

export function useStopRun() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => stopRun(id),
    onSuccess: (_r, id) => {
      void qc.invalidateQueries({ queryKey: tk.runs });
      void qc.invalidateQueries({ queryKey: tk.metrics(id) });
    },
  });
}

export function useResumeRun() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (a: { id: string; maxSteps?: number | null }) => resumeRun(a.id, a.maxSteps),
    onSuccess: (_r, a) => {
      void qc.invalidateQueries({ queryKey: tk.runs });
      void qc.invalidateQueries({ queryKey: tk.metrics(a.id) });
    },
  });
}
