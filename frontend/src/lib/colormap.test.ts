import { describe, expect, it } from 'vitest';
import { colormapCss, colormapRGB, colorizeToBytes, normalizeValues } from './colormap';

describe('colormap', () => {
  it('jet endpoints: dark blue -> dark red, green-ish in the middle', () => {
    const lo = colormapRGB('jet', 0);
    const hi = colormapRGB('jet', 1);
    expect(lo[2]).toBeGreaterThan(0.4);
    expect(lo[0]).toBe(0);
    expect(hi[0]).toBeGreaterThan(0.4);
    expect(hi[2]).toBe(0);
    const mid = colormapRGB('jet', 0.5);
    expect(mid[1]).toBe(1);
  });
  it('viridis matches published anchors', () => {
    const lo = colormapRGB('viridis', 0);
    expect(lo[0]).toBeCloseTo(0.267, 2);
    const hi = colormapRGB('viridis', 1);
    expect(hi[0]).toBeCloseTo(0.993, 2);
    expect(hi[1]).toBeCloseTo(0.906, 2);
    const mid = colormapRGB('viridis', 0.5);
    expect(mid[1]).toBeCloseTo(0.567, 2);
  });
  it('clamps out-of-range and NaN input', () => {
    expect(colormapRGB('jet', -5)).toEqual(colormapRGB('jet', 0));
    expect(colormapRGB('viridis', 7)).toEqual(colormapRGB('viridis', 1));
    expect(colormapRGB('jet', NaN)).toEqual(colormapRGB('jet', 0));
    expect(colormapCss('jet', 1)).toMatch(/^rgb\(/);
  });
  it('linear normalisation', () => {
    const { norm, scale } = normalizeValues([0, 5, 10], 'linear', 0, 10);
    expect(Array.from(norm)).toEqual([0, 0.5, 1]);
    expect(scale).toMatchObject({ lo: 0, hi: 10 });
  });
  it('dB normalisation clamps to the dynamic range with max at top', () => {
    const { norm, scale } = normalizeValues([1, 0.1, 0.001, 0], 'db', 0, 1, 40);
    expect(norm[0]).toBeCloseTo(1);
    expect(norm[1]).toBeCloseTo(0.5); // -20 dB of 40
    expect(norm[2]).toBeCloseTo(0); // -60 dB clamped
    expect(norm[3]).toBe(0);
    expect(scale).toMatchObject({ lo: -40, hi: 0, unit: 'dB' });
  });
  it('byte colourisation has 3 bytes per value', () => {
    const b = colorizeToBytes([0, 1], 'jet');
    expect(b).toHaveLength(6);
    expect(b[2]).toBeGreaterThan(100); // blue at 0
    expect(b[3]).toBeGreaterThan(100); // red at 1
  });
});
