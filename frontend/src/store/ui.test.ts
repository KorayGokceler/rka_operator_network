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

  it('prefers the frequency stored on the backend geometry, then the client memory, then the default', () => {
    const st = usePrefs.getState();
    expect(geometryFrequency(st, 'g1', { mesh_frequency_hz: 2e9 })).toBe(2e9);
    expect(geometryFrequency(st, 'g1', { mesh_frequency_hz: null })).toBe(3e8);
    expect(geometryFrequency(st, 'g1', undefined)).toBe(3e8);
    usePrefs.setState({ geometryFreqs: { g1: 1e9 }, frequencyHz: 4e8 });
    const s2 = usePrefs.getState();
    expect(geometryFrequency(s2, 'g1', { mesh_frequency_hz: 2e9 })).toBe(2e9); // backend wins
    expect(geometryFrequency(s2, 'g1', { mesh_frequency_hz: null })).toBe(1e9); // client memory
    expect(geometryFrequency(s2, 'g1', { mesh_frequency_hz: 0 })).toBe(1e9); // invalid stored value ignored
    expect(geometryFrequency(s2, 'g9', { mesh_frequency_hz: null })).toBe(4e8); // default
  });
});
