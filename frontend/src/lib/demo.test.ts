import { describe, expect, it } from 'vitest';
import {
  bandOutline,
  clampParams,
  confidenceAt,
  defaults,
  directionTo,
  fillSoupPositions,
  formatParam,
  frequencyOptions,
  interpAt,
  polarizationVector,
  randomParams,
  sliderStep,
  valFrequency,
} from './demo';
import { decodeF16, parseDemoPayload } from '../api/demo';

const P = [
  { name: 'sweep_deg', lo: -8, hi: 8, default: 0, unit: 'deg' },
  { name: 'span_scale', lo: -0.12, hi: 0.12, default: 0, unit: '-' },
];

describe('demo helpers', () => {
  it('formats parameter values with sign and unit', () => {
    expect(formatParam(5.24, 'deg')).toBe('+5.2°');
    expect(formatParam(-0.08, '-')).toBe('−8.0 %');
    expect(formatParam(0, 'deg')).toBe('±0.0°');
  });

  it('builds defaults, random and clamped designs inside the box', () => {
    expect(defaults(P)).toEqual({ sweep_deg: 0, span_scale: 0 });
    const r = randomParams(P, () => 0.999);
    expect(r.sweep_deg).toBeLessThanOrEqual(8);
    expect(r.span_scale).toBeGreaterThan(0.11);
    expect(clampParams(P, { sweep_deg: 99, span_scale: Number.NaN })).toEqual({ sweep_deg: 8, span_scale: 0 });
    expect(sliderStep(P[0])).toBeCloseTo(0.08);
  });

  it('interpolates a cut and holds the ends', () => {
    const x = [0, 10, 20];
    const y = [0, 10, null];
    expect(interpAt(x, y, 5)).toBeCloseTo(5);
    expect(interpAt(x, y, -3)).toBe(0);
    expect(interpAt(x, y, 15)).toBe(10);
    expect(interpAt([], [], 1)).toBeNull();
  });

  it('gives orthonormal incidence and polarisation vectors', () => {
    const k = directionTo(90, 0);
    expect(k[0]).toBeCloseTo(1);
    const e = polarizationVector(90, 30, 'phi');
    const k2 = directionTo(90, 30);
    expect(e[0] * k2[0] + e[1] * k2[1] + e[2] * k2[2]).toBeCloseTo(0);
    const et = polarizationVector(90, 30, 'theta');
    expect(et[2]).toBeCloseTo(-1);
  });

  it('fills triangle-soup positions in place', () => {
    const v = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const out = new Float32Array(9);
    fillSoupPositions(out, v, new Uint32Array([2, 1, 0]));
    expect(Array.from(out)).toEqual([0, 1, 0, 1, 0, 0, 0, 0, 0]);
  });
});

function payload(meta: object, arrays: { name: string; dtype: 'f32' | 'f16'; data: Uint8Array; count: number }[]): ArrayBuffer {
  // same layout as backend/app/demo.py pack(): RKAD | u32 n | json (padded) | 4-byte aligned arrays
  let head = 8 + JSON.stringify({ ...meta, arrays: arrays.map((a) => ({ ...a, data: undefined, offset: 0 })) }).length + 200;
  head += (4 - (head % 4)) % 4;
  let off = head;
  const descs = arrays.map((a) => {
    const d = { name: a.name, dtype: a.dtype, count: a.count, offset: off };
    off += a.data.length + ((4 - (a.data.length % 4)) % 4);
    return d;
  });
  const js = new TextEncoder().encode(JSON.stringify({ ...meta, arrays: descs }).padEnd(head - 8, ' '));
  const buf = new Uint8Array(off);
  buf.set([82, 75, 65, 68]);
  new DataView(buf.buffer).setUint32(4, js.length, true);
  buf.set(js, 8);
  arrays.forEach((a, i) => buf.set(a.data, descs[i].offset));
  return buf.buffer;
}

describe('demo payload', () => {
  it('decodes half floats', () => {
    // 1.0 = 0x3c00, 0.5 = 0x3800, 2^-24 = 0x0001, -2 = 0xc000
    const out = decodeF16(new Uint16Array([0x3c00, 0x3800, 0x0001, 0xc000]), 2);
    expect(Array.from(out)).toEqual([2, 1, 2 * 2 ** -24, -4]);
  });

  it('parses vertices and scaled currents', () => {
    const v = new Float32Array([1, 2, 3, 4, 5, 6]);
    const c = new Uint16Array([0x3c00, 0x3800, 0x0000]);
    const buf = payload(
      { family: 'f', params: {}, n_vertices: 2, n_triangles: 3, current: { max: 4, min: 0, unit: 'A/m', theta_deg: 90, phi_deg: 0, pol: 'theta' }, timings: { morph_ms: 1, total_ms: 2 } },
      [
        { name: 'vertices', dtype: 'f32', data: new Uint8Array(v.buffer), count: 6 },
        { name: 'current', dtype: 'f16', data: new Uint8Array(c.buffer), count: 3 },
      ],
    );
    const p = parseDemoPayload(buf, 12);
    expect(Array.from(p.vertices!)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(Array.from(p.current!)).toEqual([4, 2, 0]);
    expect(p.meta.timings.total_ms).toBe(2);
    expect(p.clientMs).toBe(12);
    expect(() => parseDemoPayload(new ArrayBuffer(4))).toThrow();
  });
});

describe('validation example frequency', () => {
  it('keeps the grid index of the current frequency (jittered design frequencies)', () => {
    expect(valFrequency([2.01e9, 2.52e9, 3.03e9], [2e9, 2.5e9, 3e9], 2.5e9)).toBe(2.52e9);
    expect(valFrequency([2.01e9, 2.52e9, 3.03e9], [2e9, 2.5e9, 3e9], 2.9e9)).toBe(3.03e9);
    expect(valFrequency([2.52e9], [2e9, 2.5e9, 3e9], 2e9)).toBe(2.52e9); // data.freq_indices subset: nearest
    expect(valFrequency([], [2e9], 2e9)).toBe(2e9);
  });
  it('adds an off-grid frequency to the options', () => {
    expect(frequencyOptions([2e9, 3e9], 2e9)).toEqual([2e9, 3e9]);
    expect(frequencyOptions([2e9, 3e9], 2.5e9)).toEqual([2e9, 2.5e9, 3e9]);
  });
});

describe('confidence', () => {
  const c = { prob_within: [[1, 0.1], [2, 0.5], [3, 0.8], [5, 0.95]] as [number, number][], outside: [] as string[] };
  it('reads the score at a tolerance and names its level', () => {
    expect(confidenceAt(c, 1)).toEqual({ score: 0.1, level: 'low' });
    expect(confidenceAt(c, 2)).toEqual({ score: 0.5, level: 'medium' });
    expect(confidenceAt(c, 3)).toEqual({ score: 0.8, level: 'high' });
    expect(confidenceAt(c, 4)).toBeNull();
    expect(confidenceAt({ ...c, outside: ['shape'] }, 5)).toEqual({ score: 0.95, level: 'outside' });
  });
  it('outlines the error bars, clamped to the plotted range and without gaps', () => {
    expect(bandOutline([0, 1, 2], [0, 10, 20], [1, 2, 3], -40, 22)).toEqual({ x: [0, 1, 2, 2, 1, 0], y: [1, 12, 22, 17, 8, -1] });
    expect(bandOutline([0, 1, 2], [0, null, 20], [1, 2, 1], -40, 40)).toEqual({ x: [0, 2, 2, 0], y: [1, 21, 19, -1] });
    expect(bandOutline([0, 1], [0, 1], [1], -40, 40)).toBeNull();
    expect(bandOutline([0, 1], [0, 1], [null, null], -40, 40)).toBeNull();
  });
});
