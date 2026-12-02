import { describe, expect, it } from 'vitest';
import {
  buildCsv,
  diffAgainst,
  effectiveAxis,
  monostaticCutQuery,
  patternGridFromResponses,
  pickAxis,
  seriesFromResponse,
  sweepKind,
  valueAt,
} from './rcsSeries';
import type { Geometry, RcsResponse } from '../api/types';
import { sphereRadiusFromGeometry } from '../pages/results/common';

const resp: RcsResponse = {
  mode: 'monostatic',
  frequency_hz: 3e8,
  tx: 'theta',
  rx: 'phi',
  theta_deg: [0, 10, 20],
  phi_deg: [0, 0, 0],
  sigma_m2: [1, 10, 100],
  sigma_dbsm: [0, 10, 20],
};

describe('rcs series helpers', () => {
  it('picks theta unless only phi varies', () => {
    expect(pickAxis([0, 10], [0, 0])).toBe('theta');
    expect(pickAxis([90, 90, 90], [0, 10, 20])).toBe('phi');
    expect(pickAxis([0, 10], [0, 30])).toBe('theta');
  });
  it('builds a series with p = rx, q = tx label', () => {
    const s = seriesFromResponse(resp);
    expect(s.key).toBe('phi_theta');
    expect(s.label).toBe('φθ');
    expect(s.x).toEqual([0, 10, 20]);
    expect(s.dbsm).toEqual([0, 10, 20]);
  });
  it('filters a bistatic observation phi cut', () => {
    const b: RcsResponse = { ...resp, mode: 'bistatic', incidence: { theta_deg: 0, phi_deg: 0 }, theta_deg: [0, 10, 0, 10], phi_deg: [0, 0, 90, 90], sigma_m2: [1, 2, 3, 4], sigma_dbsm: [0, 3, 4.7, 6] };
    expect(seriesFromResponse(b, { phi: 90 }).x).toEqual([0, 10]);
    expect(seriesFromResponse(b, { phi: 90 }).sigma).toEqual([3, 4]);
  });
  it('valueAt returns the nearest sample', () => {
    const s = seriesFromResponse(resp);
    expect(valueAt(s, 11)?.dbsm).toBe(10);
  });
  it('CSV export has header, one row per angle and optional reference', () => {
    const s = seriesFromResponse(resp);
    const csv = buildCsv('theta_deg', [s], { label: 'mie_dbsm', x: [0, 20], dbsm: [0, 20] });
    const lines = csv.trim().split('\n');
    expect(lines[0]).toBe('theta_deg,sigma_dbsm_phi_theta,sigma_m2_phi_theta,mie_dbsm');
    expect(lines).toHaveLength(4);
    expect(lines[2]).toBe('10,10,10,10');
  });
  it('difference statistics', () => {
    const d = diffAgainst([0, 10, 20], [1, 11, 21], [0, 20], [0, 20]);
    expect(d.diff).toEqual([1, 1, 1]);
    expect(d.rms).toBeCloseTo(1);
    expect(d.maxAbs).toBe(1);
  });
});

describe('swept variable detection (θ sweep, φ sweep, grid)', () => {
  it('classifies the angle sets', () => {
    expect(sweepKind([0, 10, 20], [0, 0, 0])).toBe('theta');
    expect(sweepKind([90, 90, 90], [0, 90, 180])).toBe('phi');
    expect(sweepKind([0, 10, 0, 10], [0, 0, 30, 30])).toBe('grid');
    expect(sweepKind([90], [0])).toBe('point');
    expect(sweepKind([89.9999999, 90, 90.0000001], [0, 1, 2])).toBe('phi'); // FP noise is one value
  });
  it('grid axis follows the user choice, pure sweeps decide themselves', () => {
    expect(effectiveAxis('phi', 'theta')).toBe('phi');
    expect(effectiveAxis('theta', 'phi')).toBe('theta');
    expect(effectiveAxis('point', 'phi')).toBe('theta');
    expect(effectiveAxis('grid', 'phi')).toBe('phi');
    expect(effectiveAxis('grid', 'theta')).toBe('theta');
  });
  it('builds the monostatic cut query for the chosen axis', () => {
    const th = [0, 30, 60];
    const ph = [0, 45];
    expect(monostaticCutQuery('theta', th, ph)).toEqual({ excitation_phi_deg: 0 });
    expect(monostaticCutQuery('theta', th, ph, undefined, 45)).toEqual({ excitation_phi_deg: 45 });
    expect(monostaticCutQuery('phi', th, ph, 60)).toEqual({ excitation_theta_deg: 60 });
    expect(monostaticCutQuery('phi', [90], [0, 1, 2])).toEqual({ excitation_theta_deg: 90 });
  });

  const phiSweep: RcsResponse = {
    mode: 'monostatic',
    frequency_hz: 3e8,
    tx: 'theta',
    rx: 'theta',
    theta_deg: [90, 90, 90, 90],
    phi_deg: [0, 60, 120, 180],
    sigma_m2: [1, 10, 100, 1000],
    sigma_dbsm: [0, 10, 20, 30],
  };
  it('φ sweep: x axis is φ, all samples are kept', () => {
    expect(pickAxis(phiSweep.theta_deg, phiSweep.phi_deg)).toBe('phi');
    const s = seriesFromResponse(phiSweep);
    expect(s.x).toEqual([0, 60, 120, 180]);
    expect(s.dbsm).toEqual([0, 10, 20, 30]);
    expect(s.sigma).toEqual([1, 10, 100, 1000]);
  });
  it('θ sweep: x axis is θ', () => {
    const s = seriesFromResponse({ ...phiSweep, theta_deg: [0, 10, 20, 30], phi_deg: [0, 0, 0, 0] });
    expect(s.x).toEqual([0, 10, 20, 30]);
  });
  it('grid (bistatic observations): φ-cut gives θ axis, θ-cut gives φ axis', () => {
    const grid: RcsResponse = {
      mode: 'bistatic',
      incidence: { theta_deg: 0, phi_deg: 0 },
      tx: 'theta',
      rx: 'theta',
      theta_deg: [0, 90, 0, 90, 0, 90],
      phi_deg: [0, 0, 45, 45, 90, 90],
      sigma_m2: [1, 2, 3, 4, 5, 6],
      sigma_dbsm: [0, 3, 4.8, 6, 7, 7.8],
    };
    const th = seriesFromResponse(grid, { axis: 'theta', phi: 45 });
    expect(th.x).toEqual([0, 90]);
    expect(th.sigma).toEqual([3, 4]);
    const ph = seriesFromResponse(grid, { axis: 'phi', theta: 90 });
    expect(ph.x).toEqual([0, 45, 90]);
    expect(ph.sigma).toEqual([2, 4, 6]);
    // CSV of a φ series is labelled phi_deg by the caller and keeps one row per sample
    const csv = buildCsv('phi_deg', [ph], null).trim().split('\n');
    expect(csv[0].startsWith('phi_deg,')).toBe(true);
    expect(csv).toHaveLength(4);
  });
  it('reference difference works on a φ axis (monostatic constant reference)', () => {
    const s = seriesFromResponse(phiSweep);
    const d = diffAgainst(s.x, s.dbsm, s.x, s.x.map(() => 10));
    expect(d.diff).toEqual([-10, 0, 10, 20]);
    expect(d.maxAbs).toBe(20);
  });
  it('3-D pattern grid: a φ sweep becomes a one-θ ring, φ-cuts stack into a surface', () => {
    const ring = patternGridFromResponses([phiSweep]);
    expect(ring).toEqual({ theta: [90], phi: [0, 60, 120, 180], db: [[0], [10], [20], [30]] });
    const cuts = patternGridFromResponses([
      { theta_deg: [0, 10], phi_deg: [0, 0], sigma_dbsm: [1, 2] },
      { theta_deg: [0, 10], phi_deg: [45, 45], sigma_dbsm: [3, 4] },
    ]);
    expect(cuts).toEqual({ theta: [0, 10], phi: [0, 45], db: [[1, 2], [3, 4]] });
    const single = patternGridFromResponses([{ theta_deg: [0, 10], phi_deg: [0, 0], sigma_dbsm: [1, 2] }]);
    expect(single).toEqual({ theta: [0, 10], phi: [0], db: [[1, 2]] });
    expect(patternGridFromResponses([])).toBeNull();
  });
});

describe('sphereRadiusFromGeometry', () => {
  const g = { bbox_min: [-1.5, -1.5, -1.5], bbox_max: [1.5, 1.5, 1.5] } as unknown as Geometry;
  it('reads the shape from the top level (real backend) or from params (contract example)', () => {
    expect(sphereRadiusFromGeometry({ ...g, shape: 'sphere', params: { radius: 2 } })).toBe(2);
    expect(sphereRadiusFromGeometry({ ...g, params: { shape: 'sphere', radius: 0.5 } })).toBe(0.5);
    expect(sphereRadiusFromGeometry({ ...g, shape: 'sphere', params: {} })).toBe(1.5);
    expect(sphereRadiusFromGeometry({ ...g, shape: 'plate', params: { radius: 2 } })).toBeUndefined();
    expect(sphereRadiusFromGeometry(undefined)).toBeUndefined();
  });
});
