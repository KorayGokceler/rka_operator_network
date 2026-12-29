/** State of the UAV page that lives longer than one request: the shape behind the sliders and the job on the server. */
import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError } from '../../api/client';
import { paramsKey } from '../../api/demo';
import { cancelUavJob, getUavJob, postUavCompute, postUavShape, type UavComputeRequest, type UavJob } from '../../api/uav';
import type { MeshData } from '../../api/types';
import { errorText } from './common';

const POLL_MS = 400;

export interface ShapeState {
  /** the last shape that could be built, also when the newest parameters are invalid */
  mesh: MeshData | null;
  /** parameters (paramsKey) the last answer belongs to */
  key: string | null;
  error: string | null;
  busy: boolean;
}

/**
 * Coarse shape of the newest parameters. One request at a time and always the newest next: while a slider moves, the
 * shape follows at the speed of the mesher instead of waiting for the slider to stop.
 */
export function useShape(family: string, params: Record<string, number>, client: string): ShapeState {
  const [state, setState] = useState<ShapeState>({ mesh: null, key: null, error: null, busy: true });
  const want = useRef(params);
  const busy = useRef(false);
  const done = useRef<string | null>(null);
  const alive = useRef(true);
  const pump = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    while (alive.current && paramsKey(want.current) !== done.current) {
      const p = want.current;
      const key = paramsKey(p);
      setState((s) => (s.busy ? s : { ...s, busy: true }));
      try {
        const mesh = await postUavShape(family, p, client);
        if (alive.current) setState((s) => ({ mesh: mesh ?? s.mesh, key, error: null, busy: false }));
      } catch (e) {
        if (alive.current) setState((s) => ({ ...s, key, error: errorText(e), busy: false }));
      }
      done.current = key;
    }
    busy.current = false;
  }, [family, client]);
  useEffect(() => {
    want.current = params;
    void pump();
  }, [params, pump]);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  return state;
}

export interface JobState {
  job: UavJob | null;
  /** design and model (as given to `start`) the job belongs to */
  owner: string | null;
  /** starting failed (nothing runs) */
  error: string | null;
  starting: boolean;
  start: (body: UavComputeRequest, owner: string) => Promise<void>;
  cancel: () => Promise<void>;
}

/** The running or last job of this page, polled while it runs. */
export function useUavJob(): JobState {
  const [s, setS] = useState<{ job: UavJob | null; owner: string | null; error: string | null; starting: boolean }>({ job: null, owner: null, error: null, starting: false });
  const seq = useRef(0);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  const id = s.job?.id;
  const running = s.job?.state === 'running';

  useEffect(() => {
    if (!id || !running) return;
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      const at = seq.current;
      try {
        const job = await getUavJob(id);
        if (!stop && at === seq.current) setS((x) => (x.job?.id === job.id ? { ...x, job } : x));
      } catch (e) {
        // the server was restarted: the job is gone; any other error is tried again
        if (!stop && e instanceof ApiError && e.status === 404) setS((x) => ({ ...x, job: null, error: errorText(e) }));
      }
      if (!stop) timer = setTimeout(() => void tick(), POLL_MS);
    };
    timer = setTimeout(() => void tick(), POLL_MS);
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [id, running]);

  const start = useCallback(async (body: UavComputeRequest, owner: string) => {
    const at = ++seq.current;
    setS((x) => ({ ...x, error: null, starting: true }));
    try {
      const job = await postUavCompute(body);
      if (alive.current && at === seq.current) setS({ job, owner, error: null, starting: false });
    } catch (e) {
      if (alive.current && at === seq.current) setS((x) => ({ ...x, error: errorText(e), starting: false }));
    }
  }, []);
  const cancel = useCallback(async () => {
    if (!id) return;
    seq.current++;
    try {
      const job = await cancelUavJob(id);
      if (alive.current) setS((x) => (x.job?.id === job.id ? { ...x, job } : x));
    } catch {
      /* the next poll tells */
    }
  }, [id]);
  return { ...s, start, cancel };
}
