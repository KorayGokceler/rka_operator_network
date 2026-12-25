import type { JobStatus, MeshEvent, SetupEvent, SolverEvent, SolverStage } from '../api/types';
import { bt, getT } from '../i18n';

export const STAGES: SolverStage[] = ['mesh', 'fill', 'precondition', 'solve', 'farfield', 'write'];

export interface ExcitationRecord {
  excitation: number;
  iterations: number;
  residual: number;
  seconds: number;
}

export interface JobStreamState {
  status: JobStatus | null;
  stage: SolverStage | null;
  /** stages that have been passed */
  doneStages: SolverStage[];
  stageFraction: number;
  stageMessage: string | null;
  excitation: number | null;
  nExcitations: number | null;
  iteration: number | null;
  residual: number | null;
  /** residual vs iteration for the current excitation */
  history: { it: number; res: number }[];
  completed: ExcitationRecord[];
  mesh: MeshEvent | null;
  setup: SetupEvent | null;
  version: string | null;
  threads: number | null;
  error: string | null;
  result: { output: string; seconds: number; peak_memory_bytes: number } | null;
  eventCount: number;
  /** the events shown in the log; `logLine` writes them in the language of the interface */
  log: SolverEvent[];
}

export const initialJobStream: JobStreamState = {
  status: null,
  stage: null,
  doneStages: [],
  stageFraction: 0,
  stageMessage: null,
  excitation: null,
  nExcitations: null,
  iteration: null,
  residual: null,
  history: [],
  completed: [],
  mesh: null,
  setup: null,
  version: null,
  threads: null,
  error: null,
  result: null,
  eventCount: 0,
  log: [],
};

const MAX_LOG = 200;

function pushLog(state: JobStreamState, ev: SolverEvent): SolverEvent[] {
  const log = state.log.length >= MAX_LOG ? state.log.slice(state.log.length - MAX_LOG + 1) : state.log.slice();
  log.push(ev);
  return log;
}

function enterStage(stage: SolverStage): Partial<JobStreamState> {
  const idx = STAGES.indexOf(stage);
  const done = STAGES.slice(0, Math.max(idx, 0));
  return { stage, doneStages: done, stageFraction: 0 };
}

/** Text of one log entry in the current language. */
export function logLine(ev: SolverEvent): string {
  const i18n = getT();
  const t = i18n.jobLog;
  switch (ev.event) {
    case 'start':
      return t.started(ev.version, ev.threads);
    case 'mesh':
      return t.mesh(ev.n_triangles, ev.n_unknowns);
    case 'setup':
      return t.setup(ev.method, ev.formulation);
    case 'stage':
      return ev.message ? `[${ev.stage}] ${bt(ev.message)}` : `[${ev.stage}]`;
    case 'done':
      return t.done(ev.seconds.toFixed(1));
    case 'error':
      return t.error(bt(ev.message));
    case 'status':
      return t.status(i18n.status[ev.status] ?? ev.status);
    default:
      return '';
  }
}

/** Pure reducer folding one solver/WebSocket event into the stream state. */
export function reduceJobEvent(state: JobStreamState, ev: SolverEvent): JobStreamState {
  const base = { ...state, eventCount: state.eventCount + 1 };
  switch (ev.event) {
    case 'start':
      return {
        ...base,
        version: ev.version,
        threads: ev.threads,
        stage: 'mesh',
        log: pushLog(state, ev),
      };
    case 'mesh':
      return {
        ...base,
        mesh: ev,
        doneStages: ['mesh'],
        stage: 'mesh',
        log: pushLog(state, ev),
      };
    case 'setup':
      return {
        ...base,
        setup: ev,
        log: pushLog(state, ev),
      };
    case 'stage': {
      return {
        ...base,
        ...enterStage(ev.stage),
        stageMessage: ev.message ?? null,
        history: ev.stage === 'solve' ? [] : state.history,
        log: pushLog(state, ev),
      };
    }
    case 'progress':
      if (ev.stage !== state.stage) {
        return { ...base, ...enterStage(ev.stage), stageFraction: ev.fraction };
      }
      return { ...base, stageFraction: ev.fraction };
    case 'iteration': {
      const sameExc = state.excitation === ev.excitation;
      const history = sameExc ? state.history.slice() : [];
      history.push({ it: ev.iteration, res: ev.residual });
      return {
        ...base,
        stage: 'solve',
        excitation: ev.excitation,
        nExcitations: ev.n_excitations,
        iteration: ev.iteration,
        residual: ev.residual,
        history,
      };
    }
    case 'excitation_done':
      return {
        ...base,
        excitation: ev.excitation,
        nExcitations: ev.n_excitations,
        completed: [
          ...state.completed,
          { excitation: ev.excitation, iterations: ev.iterations, residual: ev.residual, seconds: ev.seconds },
        ],
        stageFraction: (ev.excitation + 1) / ev.n_excitations,
      };
    case 'done':
      return {
        ...base,
        result: { output: ev.output, seconds: ev.seconds, peak_memory_bytes: ev.peak_memory_bytes },
        doneStages: [...STAGES],
        stage: 'write',
        stageFraction: 1,
        log: pushLog(state, ev),
      };
    case 'error':
      return { ...base, error: ev.message, log: pushLog(state, ev) };
    case 'status':
      return { ...base, status: ev.status, log: pushLog(state, ev) };
    default:
      return base;
  }
}

export function reduceJobEvents(events: SolverEvent[], init: JobStreamState = initialJobStream): JobStreamState {
  return events.reduce(reduceJobEvent, init);
}
