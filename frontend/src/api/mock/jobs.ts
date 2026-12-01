/** Deterministic event timelines for mock jobs (same events the real solver would stream). */
import type { JobConfig, MeshEvent, SetupEvent, SolverEvent } from '../types';
import { countExcitations } from '../../lib/angles';
import { iterationsFor, residualHistory } from './physics';

export interface TimedEvent {
  /** seconds since the job started */
  t: number;
  ev: SolverEvent;
}

export interface TimelineInput {
  config: JobConfig;
  mesh: Omit<MeshEvent, 'event'>;
  failAt?: { t: number; message: string };
}

export function resolveMethod(cfg: JobConfig, nUnknowns: number): 'mom' | 'mlfma' {
  if (cfg.method === 'mom' || cfg.method === 'mlfma') return cfg.method;
  return nUnknowns <= 15000 ? 'mom' : 'mlfma';
}

export function resolveFormulation(cfg: JobConfig, closed: boolean): 'EFIE' | 'MFIE' | 'CFIE' {
  if (cfg.formulation.type !== 'auto') return cfg.formulation.type;
  return closed ? 'CFIE' : 'EFIE';
}

export function setupFor(cfg: JobConfig, mesh: Omit<MeshEvent, 'event'>): Omit<SetupEvent, 'event'> {
  const method = resolveMethod(cfg, mesh.n_unknowns);
  const N = mesh.n_unknowns;
  return {
    method,
    formulation: resolveFormulation(cfg, mesh.closed),
    levels: method === 'mlfma' ? Math.max(3, Math.ceil(Math.log(Math.max(N / 40, 8)) / Math.log(4)) + 1) : undefined,
    memory_bytes: method === 'mom' ? 16 * N * N : Math.round(9000 * N),
  };
}

export function buildTimeline(input: TimelineInput): { events: TimedEvent[]; total: number } {
  const { config, mesh } = input;
  const nExc = Math.max(1, countExcitations(config.excitation));
  const tol = config.solver.tol;
  const events: TimedEvent[] = [];
  const push = (t: number, ev: SolverEvent) => events.push({ t, ev });

  push(0, { event: 'status', status: 'running' });
  push(0.05, { event: 'start', version: '0.1.0', threads: 4 });
  push(0.3, { event: 'mesh', ...mesh });
  const setup = setupFor(config, mesh);
  push(0.5, { event: 'setup', ...setup });

  let t = 0.6;
  const stageWithProgress = (stage: 'fill' | 'precondition' | 'farfield' | 'write', dur: number, steps: number, msg: string) => {
    push(t, { event: 'stage', stage, message: msg });
    for (let i = 1; i <= steps; i++) push(t + (dur * i) / steps, { event: 'progress', stage, fraction: i / steps });
    t += dur;
  };
  stageWithProgress('fill', 1.4, 10, setup.method === 'mom' ? 'Yoğun Z matrisi dolduruluyor' : 'Yakın alan matrisi ve MLFMA ağacı');
  stageWithProgress('precondition', 0.6, 4, 'Ön koşullayıcı kuruluyor');

  const solveDur = Math.min(75, Math.max(5, nExc * 0.35));
  push(t, { event: 'stage', stage: 'solve', message: `${nExc} uyarım çözülüyor` });
  const perExc = solveDur / nExc;
  const sampleAll = nExc <= 400;
  let secondsAcc = 0;
  for (let e = 0; e < nExc; e++) {
    const t0 = t + e * perExc;
    const hist = residualHistory(e, nExc, tol);
    const n = iterationsFor(e, nExc);
    const stride = sampleAll ? 1 : Math.max(1, Math.floor(n / 3));
    for (let i = 0; i < n; i += stride) {
      push(t0 + (perExc * (i + 1)) / (n + 1), {
        event: 'iteration',
        excitation: e,
        n_excitations: nExc,
        iteration: i + 1,
        residual: hist[i],
      });
    }
    push(t0 + perExc, {
      event: 'excitation_done',
      excitation: e,
      n_excitations: nExc,
      iterations: n,
      residual: hist[n - 1],
      seconds: perExc,
    });
    secondsAcc += perExc;
  }
  void secondsAcc;
  t += solveDur;
  stageWithProgress('farfield', 0.8, 4, 'Uzak alan ve RCS hesaplanıyor');
  stageWithProgress('write', 0.4, 2, 'Sonuç dosyası yazılıyor');
  push(t, {
    event: 'done',
    output: '/data/jobs/result.h5',
    seconds: t,
    peak_memory_bytes: setup.memory_bytes + 180e6,
  });
  push(t + 0.01, { event: 'status', status: 'completed' });
  let total = t + 0.01;

  if (input.failAt) {
    const cut = events.filter((x) => x.t < input.failAt!.t);
    cut.push({ t: input.failAt.t, ev: { event: 'error', message: input.failAt.message } });
    cut.push({ t: input.failAt.t + 0.01, ev: { event: 'status', status: 'failed' } });
    total = input.failAt.t + 0.01;
    return { events: cut, total };
  }
  return { events, total };
}

/** index of the last event with t <= elapsed (or -1) */
export function lastIndexUpTo(events: TimedEvent[], elapsed: number): number {
  let lo = 0;
  let hi = events.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (events[mid].t <= elapsed) {
      ans = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return ans;
}
