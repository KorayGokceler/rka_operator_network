import { describe, expect, it } from 'vitest';
import { buildCsv, diffAgainst, pickAxis, seriesFromResponse, valueAt } from './rcsSeries';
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
    expect(seriesFromResponse(b, 90).x).toEqual([0, 10]);
    expect(seriesFromResponse(b, 90).sigma).toEqual([3, 4]);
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
