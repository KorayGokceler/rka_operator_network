import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import * as api from './client';
import type { CreateJobRequest, GenerateGeometryRequest, Job } from './types';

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
};

export const useHealth = () =>
  useQuery({ queryKey: qk.health, queryFn: api.getHealth, refetchInterval: 10000, retry: 0, meta: { silent: true } });

export const useSystem = () =>
  useQuery({ queryKey: qk.system, queryFn: api.getSystem, refetchInterval: 15000, retry: 0, meta: { silent: true } });

export const useShapes = () => useQuery({ queryKey: qk.shapes, queryFn: api.getShapes, staleTime: Infinity });

export const useGeometries = () => useQuery({ queryKey: qk.geometries, queryFn: api.listGeometries });

export const useGeometry = (id: string | null | undefined) =>
  useQuery({ queryKey: qk.geometry(id ?? ''), queryFn: () => api.getGeometry(id!), enabled: !!id });

export const useMesh = (id: string | null | undefined) =>
  useQuery({ queryKey: qk.mesh(id ?? ''), queryFn: () => api.getMesh(id!), enabled: !!id, staleTime: Infinity, gcTime: 10 * 60 * 1000 });

export const useEstimate = (id: string | null | undefined, frequencyHz: number) =>
  useQuery({
    queryKey: qk.estimate(id ?? '', frequencyHz),
    queryFn: () => api.getEstimate(id!, frequencyHz),
    enabled: !!id && frequencyHz > 0,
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
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.geometries }),
  });
}

export function useUploadGeometry() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (a: { file: File; scale: number; name?: string; edgeLength?: number }) => api.uploadGeometry(a.file, a.scale, a.name, a.edgeLength),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.geometries }),
  });
}

export function useDeleteGeometry() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteGeometry(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.geometries }),
  });
}

export function useCreateJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (req: CreateJobRequest) => api.createJob(req),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.jobs }),
  });
}

export function useDeleteJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteJob(id),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: qk.jobs });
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
