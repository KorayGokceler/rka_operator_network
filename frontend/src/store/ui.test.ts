import { beforeEach, describe, expect, it } from 'vitest';
import { geometryFrequency, usePrefs } from './ui';

describe('per-geometry frequency', () => {
  beforeEach(() => usePrefs.setState({ frequencyHz: 3e8, geometryFreqs: {} }));

  it('falls back to the global frequency until a geometry has its own', () => {
    expect(geometryFrequency(usePrefs.getState(), 'g1')).toBe(3e8);
    usePrefs.getState().setGeometryFreq('g1', 1e9);
    expect(geometryFrequency(usePrefs.getState(), 'g1')).toBe(1e9);
    expect(geometryFrequency(usePrefs.getState(), 'g2')).toBe(1e9); // last used becomes the global default
    usePrefs.getState().setGeometryFreq('g2', 5e8);
    expect(geometryFrequency(usePrefs.getState(), 'g1')).toBe(1e9);
  });

  it('ignores non-positive frequencies', () => {
    usePrefs.getState().setGeometryFreq('g1', 0);
    expect(usePrefs.getState().geometryFreqs).toEqual({});
  });
});
