import type {
  AngleSpec,
  FormulationType,
  JobConfig,
  MethodType,
  Polarization,
  PreconditionerType,
  SaveCurrents,
  SolverType,
} from '../api/types';
import { countAngleSpec, expandAngleSpec, parseAngleList } from './angles';

export type AngleMode = 'single' | 'range' | 'list';

export interface AngleForm {
  mode: AngleMode;
  single: number;
  start: number;
  stop: number;
  step: number;
  list: string;
}

export function angleForm(partial: Partial<AngleForm> & { single?: number } = {}): AngleForm {
  return { mode: 'single', single: 0, start: 0, stop: 180, step: 1, list: '0, 30, 60', ...partial };
}

/** Converts the form state into the solver-contract AngleSpec; null when invalid. */
export function angleFormToSpec(f: AngleForm): AngleSpec | null {
  switch (f.mode) {
    case 'single':
      return Number.isFinite(f.single) ? f.single : null;
    case 'range': {
      if (![f.start, f.stop, f.step].every(Number.isFinite) || f.step === 0) return null;
      if ((f.stop - f.start) * f.step < 0) return null;
      if (f.start === f.stop) return f.start;
      return { start: f.start, stop: f.stop, step: f.step };
    }
    case 'list':
      return parseAngleList(f.list);
  }
}

export interface JobForm {
  geometryId: string | null;
  name: string;
  frequencyHz: number;
  formulation: FormulationType;
  alpha: number;
  method: MethodType;
  mlfmaDigits: number;
  leafBox: number;
  solverType: SolverType;
  restart: number;
  tol: number;
  maxIter: number;
  preconditioner: PreconditionerType;
  mode: 'monostatic' | 'bistatic';
  theta: AngleForm;
  phi: AngleForm;
  polTheta: boolean;
  polPhi: boolean;
  obsTheta: AngleForm;
  obsPhi: AngleForm;
  saveCurrents: SaveCurrents;
  saveCoefficients: boolean;
}

export const MAX_EXCITATIONS = 20000;

export function defaultJobForm(geometryId: string | null, frequencyHz = 3e8): JobForm {
  return {
    geometryId,
    name: '',
    frequencyHz,
    formulation: 'auto',
    alpha: 0.5,
    method: 'auto',
    mlfmaDigits: 3,
    leafBox: 0.25,
    solverType: 'gmres',
    restart: 50,
    tol: 1e-3,
    maxIter: 1000,
    preconditioner: 'auto',
    mode: 'monostatic',
    theta: angleForm({ mode: 'range', start: 0, stop: 180, step: 5 }),
    phi: angleForm({ mode: 'single', single: 0 }),
    polTheta: true,
    polPhi: true,
    obsTheta: angleForm({ mode: 'range', start: 0, stop: 180, step: 1 }),
    obsPhi: angleForm({ mode: 'single', single: 0 }),
    saveCurrents: 'first',
    saveCoefficients: false,
  };
}

export function selectedPols(f: Pick<JobForm, 'polTheta' | 'polPhi'>): Polarization[] {
  const p: Polarization[] = [];
  if (f.polTheta) p.push('theta');
  if (f.polPhi) p.push('phi');
  return p;
}

export function buildJobConfig(f: JobForm): JobConfig | null {
  const theta = angleFormToSpec(f.theta);
  const phi = angleFormToSpec(f.phi);
  if (theta === null || phi === null) return null;
  const cfg: JobConfig = {
    frequency_hz: f.frequencyHz,
    formulation: { type: f.formulation, alpha: f.alpha },
    method: f.method,
    mlfma: { digits: f.mlfmaDigits, leaf_box_wavelengths: f.leafBox, near_field_precision: 'single' },
    solver: {
      type: f.solverType,
      restart: f.restart,
      tol: f.tol,
      max_iter: f.maxIter,
      preconditioner: f.preconditioner,
    },
    excitation: { mode: f.mode, theta_deg: theta, phi_deg: phi, polarizations: selectedPols(f) },
    outputs: { save_currents: f.saveCurrents, save_coefficients: f.saveCoefficients },
  };
  if (f.mode === 'bistatic') {
    const ot = angleFormToSpec(f.obsTheta);
    const op = angleFormToSpec(f.obsPhi);
    if (ot === null || op === null) return null;
    cfg.observation = { theta_deg: ot, phi_deg: op };
  }
  return cfg;
}

export interface FormErrors {
  geometry?: boolean;
  frequency?: boolean;
  angles?: boolean;
  pols?: boolean;
  tol?: boolean;
  tooMany?: boolean;
  directMlfma?: boolean;
}

export function validateJobForm(f: JobForm): FormErrors {
  const e: FormErrors = {};
  if (!f.geometryId) e.geometry = true;
  if (!(f.frequencyHz > 0)) e.frequency = true;
  const cfg = buildJobConfig(f);
  if (!cfg || expandAngleSpec(cfg.excitation.theta_deg).length === 0 || expandAngleSpec(cfg.excitation.phi_deg).length === 0)
    e.angles = true;
  if (cfg?.observation) {
    if (countAngleSpec(cfg.observation.theta_deg) === 0 || countAngleSpec(cfg.observation.phi_deg) === 0) e.angles = true;
  }
  if (!f.polTheta && !f.polPhi) e.pols = true;
  if (!(f.tol > 0 && f.tol < 1)) e.tol = true;
  if (f.solverType === 'direct' && f.method === 'mlfma') e.directMlfma = true;
  if (cfg) {
    const n =
      countAngleSpec(cfg.excitation.theta_deg) *
      countAngleSpec(cfg.excitation.phi_deg) *
      Math.max(1, cfg.excitation.polarizations.length);
    if (n > MAX_EXCITATIONS) e.tooMany = true;
  }
  return e;
}

export function hasErrors(e: FormErrors): boolean {
  return Object.values(e).some(Boolean);
}
