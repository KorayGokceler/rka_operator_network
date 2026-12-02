import { describe, expect, it } from 'vitest';
import type { Geometry } from '../api/types';
import { canRemesh, geometryPollInterval, geometryStatus, isFailed, isProcessing, isReady, progressFraction, stageText } from './geometry';

const base = { source: 'uploaded' as const, filename: 'a.igs', shape: undefined, cad_report: null };

describe('geometry status helpers', () => {
  it('treats a missing status (old backends) as ready', () => {
    expect(geometryStatus({})).toBe('ready');
    expect(isReady({})).toBe(true);
    expect(isProcessing({ status: 'processing' })).toBe(true);
    expect(isFailed({ status: 'failed' })).toBe(true);
    expect(isReady({ status: 'failed' })).toBe(false);
  });

  it('polls once a second only while something is processing', () => {
    const g = (status: Geometry['status']) => ({ status }) as Geometry;
    expect(geometryPollInterval(undefined)).toBe(false);
    expect(geometryPollInterval([g('ready'), g('failed')])).toBe(false);
    expect(geometryPollInterval([g('ready'), g('processing')])).toBe(1000);
  });

  it('remesh is offered for CAD and generated geometries only', () => {
    expect(canRemesh({ ...base })).toBe(true);
    expect(canRemesh({ ...base, filename: 'a.msh' })).toBe(false);
    expect(canRemesh({ ...base, source: 'generated', filename: undefined, shape: 'sphere' })).toBe(true);
    expect(canRemesh({ ...base, source: 'generated', filename: undefined, shape: undefined })).toBe(false);
  });

  it('formats stage text in Turkish and clamps the fraction', () => {
    expect(stageText({ stage: 'heal', message: '', fraction: 0.3, attempt: 2, n_attempts: 6 })).toBe('Onarım 2/6');
    expect(stageText({ stage: 'mesh', message: '', fraction: 0.7 })).toBe('Ağ üretiliyor');
    expect(stageText(null)).toBe('Sırada bekliyor');
    expect(progressFraction({ stage: 'x', message: '', fraction: 1.7 })).toBe(1);
    expect(progressFraction(undefined)).toBe(0);
  });
});
