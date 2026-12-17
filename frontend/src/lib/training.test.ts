import { describe, expect, it } from 'vitest';
import {
  defaultRunName,
  flatten,
  formatPercent,
  formatShortDuration,
  lossComponents,
  parseInput,
  points,
  RUN_NAME_RE,
  sameValue,
  statusClass,
  unflatten,
} from './training';

describe('training config helpers', () => {
  it('flattens and unflattens, keeping trainer_kwargs as one value', () => {
    const cfg = { seed: 1, data: { batch_size: 2, shards: ['a.h5'] }, train: { lr: 1e-3, trainer_kwargs: { val_check_interval: 50 } } };
    const flat = flatten(cfg);
    expect(flat).toEqual({
      seed: 1,
      'data.batch_size': 2,
      'data.shards': ['a.h5'],
      'train.lr': 1e-3,
      'train.trainer_kwargs': { val_check_interval: 50 },
    });
    expect(unflatten(flat)).toEqual(cfg);
  });

  it('compares values structurally, independent of key order', () => {
    expect(sameValue({ a: 1, b: [1, 2] }, { b: [1, 2], a: 1 })).toBe(true);
    expect(sameValue([1, 2], [2, 1])).toBe(false);
    expect(sameValue(null, undefined)).toBe(false);
    expect(sameValue(3, 3)).toBe(true);
  });

  it('parses typed input by schema type with Turkish errors', () => {
    const int = { type: 'int' as const, nullable: false, min: 1, max: 10 };
    expect(parseInput(int, '4')).toEqual({ value: 4, error: null });
    expect(parseInput(int, '4.5').error).toBe('tam sayı olmalı');
    expect(parseInput(int, '0').error).toBe('en az 1');
    expect(parseInput(int, '11').error).toBe('en çok 10');
    expect(parseInput(int, 'x').error).toBe('sayı olmalı');
    expect(parseInput(int, '').error).toBe('boş bırakılamaz');
    const flt = { type: 'float' as const, nullable: true, min: null, max: null };
    expect(parseInput(flt, '1e-3').value).toBe(0.001);
    expect(parseInput(flt, '0,5').value).toBe(0.5);
    expect(parseInput(flt, 'null')).toEqual({ value: null, error: null });
    const list = { type: 'list' as const, nullable: true, min: null, max: null };
    expect(parseInput(list, '[0, 2]').value).toEqual([0, 2]);
    expect(parseInput(list, '{"a": 1}').error).toContain('liste');
  });
});

describe('training curves', () => {
  it('lists informative loss components, known terms first', () => {
    const train = { step: [1, 2], t: [0, 1], series: { total: [2, 1], sigma: [1, 0.5], coef: [0, 0], F: [0.3, 0.2], grad_norm: [5, 4], coef_rel: [0.5, 0.4] } };
    const val = { step: [2], t: [1], series: { loss: [1.1], total: [1.5], sigma: [0.6], coef: [0.4], coef_rel: [0.2], raw_sigma: [0.7], zz: [1] } };
    expect(lossComponents(train, val)).toEqual(['sigma', 'F', 'coef', 'zz']);
  });

  it('drops missing points', () => {
    expect(points([1, 2, 3], [1, null, 3])).toEqual({ x: [1, 3], y: [1, 3] });
    expect(points([1], undefined)).toEqual({ x: [], y: [] });
  });
});

describe('training formatting', () => {
  it('formats durations, percents and status classes', () => {
    expect(formatShortDuration(12)).toBe('12 sn');
    expect(formatShortDuration(250)).toBe('4 dk 10 sn');
    expect(formatShortDuration(7500)).toBe('2 sa 05 dk');
    expect(formatShortDuration(null)).toBe('—');
    expect(formatPercent(0.1234)).toBe('%12.3');
    expect(statusClass('finished')).toBe('ok');
    expect(statusClass('training')).toBe('running');
    expect(statusClass('stopped')).toBe('cancelled');
  });

  it('builds valid default run names', () => {
    const n = defaultRunName('hizli', new Date(2026, 0, 2, 3, 4));
    expect(n).toBe('hizli-20260102-0304');
    expect(RUN_NAME_RE.test(n)).toBe(true);
    expect(RUN_NAME_RE.test('bad name')).toBe(false);
  });
});
