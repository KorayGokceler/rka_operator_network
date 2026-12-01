import { useEffect, useRef, useState } from 'react';
import { openJobStream, type StreamConnectionState } from './client';
import type { SolverEvent } from './types';
import { initialJobStream, reduceJobEvent, type JobStreamState } from '../lib/jobStream';

/**
 * Subscribes to a job's event stream. Events are buffered and folded into state
 * once per animation frame so a long replay does not trigger thousands of renders.
 */
export function useJobStream(
  jobId: string | undefined,
  shouldReconnect?: () => boolean,
): { state: JobStreamState; connection: StreamConnectionState } {
  const [state, setState] = useState<JobStreamState>(initialJobStream);
  const [connection, setConnection] = useState<StreamConnectionState>('connecting');
  const buffer = useRef<SolverEvent[]>([]);
  const resetFlag = useRef(false);
  const raf = useRef<number | null>(null);
  const reconnectRef = useRef(shouldReconnect);
  reconnectRef.current = shouldReconnect;

  useEffect(() => {
    if (!jobId) return;
    buffer.current = [];
    resetFlag.current = true;
    setState(initialJobStream);
    setConnection('connecting');

    const flush = () => {
      raf.current = null;
      const evs = buffer.current;
      buffer.current = [];
      const reset = resetFlag.current;
      resetFlag.current = false;
      if (!evs.length && !reset) return;
      setState((prev) => evs.reduce(reduceJobEvent, reset ? initialJobStream : prev));
    };
    const schedule = () => {
      if (raf.current === null) {
        raf.current = typeof requestAnimationFrame === 'function' ? requestAnimationFrame(flush) : (setTimeout(flush, 16) as unknown as number);
      }
    };

    let dispose: (() => void) | null = null;
    // defer so React StrictMode's immediate unmount/remount does not open (and abort) a socket
    const starter = setTimeout(() => {
      dispose = openJobStream(jobId, {
        shouldReconnect: () => reconnectRef.current?.() ?? true,
        onEvent: (ev) => {
          buffer.current.push(ev);
          schedule();
        },
        onReset: () => {
          buffer.current = [];
          resetFlag.current = true;
          schedule();
        },
        onState: setConnection,
      });
    }, 0);
    return () => {
      clearTimeout(starter);
      dispose?.();
      if (raf.current !== null) {
        if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf.current);
        raf.current = null;
      }
    };
  }, [jobId]);

  return { state, connection };
}
