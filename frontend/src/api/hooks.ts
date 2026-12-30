import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import * as api from './client';
import type { CreateJobRequest, DatasetImportRequest, GenerateGeometryRequest, Geometry, Job, RemeshRequest } from './types';
import { geometryPollInterval, isProcessing } from '../lib/geometry';

export const qk = {
  health: ['health'] as const,
  system: ['system'] as const,
  shapes: ['shapes'] as const,
  geometries: ['geometries'] as const,
  geometry: (id: string) => ['geometry', id] as const,
  mesh: (id: string) => ['mesh', id] as const,
  estimate: (id: string, f: number) => ['estimate', id, f] as const,
  jobs: ['jobs'] as const,
  job: (id: string) => ['job', id] as const,
  datasets: ['datasets'] as const,
  datasetCatalog: ['datasets', 'catalog'] as const,
  datasetDesigns: (file: string) => ['datasetDesigns', file] as const,
};

export const useHealth = () =>
  useQuery({ queryKey: qk.health, queryFn: api.getHealth, refetchInterval: 10000, retry: 0, meta: { silent: true } });

export const useSystem = () =>
  useQuery({ queryKey: qk.system, queryFn: api.getSystem, refetchInterval: 15000, retry: 0, meta: { silent: true } });

export const useShapes = () => useQuery({ queryKey: qk.shapes, queryFn: api.getShapes, staleTime: Infinity });

/** Geometry list; polled every second while any geometry is being processed in the background. */
export const useGeometries = () =>
  useQuery({
    queryKey: qk.geometries,
    queryFn: api.listGeometries,
    refetchInterval: (q) => geometryPollInterval(q.state.data as Geometry[] | undefined),
  });

export const useGeometry = (id: string | null | undefined) =>
  useQuery({
    queryKey: qk.geometry(id ?? ''),
    queryFn: () => api.getGeometry(id!),
    enabled: !!id,
    refetchInterval: (q) => (isProcessing(q.state.data as Geometry | undefined) ? 1000 : false),
  });

/** Mesh of a geometry; `enabled` must be false while the geometry is not ready (the backend answers 409). */
export const useMesh = (id: string | null | undefined, enabled = true) =>
  useQuery({
    queryKey: qk.mesh(id ?? ''),
    queryFn: () => api.getMesh(id!),
    enabled: !!id && enabled,
    staleTime: Infinity,
    gcTime: 10 * 60 * 1000,
  });

export const useEstimate = (id: string | null | undefined, frequencyHz: number, enabled = true) =>
  useQuery({
    queryKey: qk.estimate(id ?? '', frequencyHz),
    queryFn: () => api.getEstimate(id!, frequencyHz),
    enabled: !!id && frequencyHz > 0 && enabled,
    placeholderData: keepPreviousData,
    meta: { silent: true },
  });

export const useJobs = () =>
  useQuery({
    queryKey: qk.jobs,
    queryFn: api.listJobs,
    refetchInterval: (q) => {
      const data = q.state.data as Job[] | undefined;
      return data?.some((j) => j.status === 'running' || j.status === 'queued') ? 1500 : 6000;
    },
  });

export const useJob = (id: string | undefined) =>
  useQuery({
    queryKey: qk.job(id ?? ''),
    queryFn: () => api.getJob(id!),
    enabled: !!id,
    refetchInterval: (q) => {
      const j = q.state.data as Job | undefined;
      return j && (j.status === 'running' || j.status === 'queued') ? 2000 : false;
    },
  });

export function useGenerateGeometry() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: GenerateGeometryRequest) => api.generateGeometry(req),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.geometries }),
  });
}

export function useUploadGeometry() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (a: { file: File; scale: number; name?: string; edgeLength?: number; onProgress?: api.UploadProgressCb }) =>
      api.uploadGeometry(a.file, a.scale, a.name, a.edgeLength, a.onProgress),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.geometries }),
  });
}

/** Re-mesh a CAD / generated geometry; the geometry flips to "processing" and the list starts polling. */
export function useRemeshGeometry() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (a: { id: string; req: RemeshRequest }) => api.remeshGeometry(a.id, a.req),
    onSuccess: (_g, a) => {
      qc.removeQueries({ queryKey: qk.mesh(a.id) });
      qc.removeQueries({ queryKey: ['estimate', a.id] });
      void qc.invalidateQueries({ queryKey: qk.geometries });
      void qc.invalidateQueries({ queryKey: qk.geometry(a.id) });
    },
  });
}

export function useDeleteGeometry() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteGeometry(id),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.geometries }),
  });
}

export function useCreateJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: CreateJobRequest) => api.createJob(req),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.jobs }),
  });
}

export function useDeleteJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteJob(id),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: qk.jobs });
    },
  });
}

/* ------------------------------------------------------------------ results */

const FOREVER = { staleTime: Infinity, gcTime: 15 * 60 * 1000 } as const;

export function rcsQueryOptions(jobId: string, q: api.RcsQuery) {
  return {
    queryKey: ['rcs', jobId, q.tx, q.rx, q.excitation_phi_deg ?? null, q.excitation_theta_deg ?? null, q.incidence_index ?? null] as const,
    queryFn: () => api.getRcs(jobId, q),
    ...FOREVER,
  };
}

export const useCurrents = (jobId: string | undefined, excitation: number, enabled = true) =>
  useQuery({
    queryKey: ['currents', jobId, excitation],
    queryFn: () => api.getCurrents(jobId!, excitation),
    enabled: !!jobId && enabled,
    retry: 0,
    meta: { silent: true },
    ...FOREVER,
  });

export const useConvergence = (jobId: string | undefined) =>
  useQuery({
    queryKey: ['convergence', jobId],
    queryFn: () => api.getConvergence(jobId!),
    enabled: !!jobId,
    ...FOREVER,
  });

export const useDatasets = () => useQuery({ queryKey: qk.datasets, queryFn: () => api.listDatasets() });

/** Every design of every shard under the dataset folders; polls while the background folder scan runs. */
export const useDatasetCatalog = () =>
  useQuery({
    queryKey: qk.datasetCatalog,
    queryFn: () => api.getDatasetCatalog(),
    refetchInterval: (q) => (q.state.data?.scanning ? 2000 : false),
    staleTime: 30_000,
  });

export function useRefreshDatasets() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.getDatasetCatalog(true),
    onSuccess: (d) => {
      qc.setQueryData(qk.datasetCatalog, d);
      void qc.invalidateQueries({ queryKey: qk.datasets });
    },
  });
}

export const useDatasetDesigns = (file: string | null) =>
  useQuery({ queryKey: qk.datasetDesigns(file ?? ''), queryFn: () => api.getDatasetDesigns(file!), enabled: !!file });

export function useImportDataset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: DatasetImportRequest) => api.importDataset(req),
    onSuccess: (_d, req) => {
      void qc.invalidateQueries({ queryKey: qk.jobs });
      void qc.invalidateQueries({ queryKey: qk.geometries });
      void qc.invalidateQueries({ queryKey: qk.datasetDesigns(req.file) });
      void qc.invalidateQueries({ queryKey: qk.datasetCatalog });
    },
  });
}
