import { describe, expect, it } from 'vitest';
import type { CadReport } from '../api/types';
import { cadWarnings, filledPerimeter, isCadFile, UPLOAD_ACCEPT } from './cad';

const base: CadReport = {
  format: 'IGES',
  units_note: 'OpenCASCADE mm → m',
  scale: 1,
  model_diagonal_m: 21,
  n_solids: 0,
  n_faces: 108,
  healed: true,
  tolerance_mm: 1.07,
  attempts: [],
  n_filled_holes: 2,
  filled_holes: [
    { edges: 4, perimeter_m: 1.0 },
    { edges: 4, perimeter_m: 0.5 },
  ],
  max_filled_perimeter_m: 2.8,
  n_remaining_holes: 0,
  remaining_holes: [],
  remaining_boundary_edges: 0,
  non_manifold_edges: 0,
  closed: true,
  fused_solids: 0,
  seconds: 40,
  warnings: ['CAD onarıldı: 2 küçük delik dolduruldu'],
};

describe('cad helpers', () => {
  it('detects STEP and IGES names', () => {
    for (const n of ['a.step', 'A.STP', 'b.iges', 'c.IGS']) expect(isCadFile(n)).toBe(true);
    for (const n of ['a.msh', 'a.stl', 'a.step.bak', '', undefined]) expect(isCadFile(n)).toBe(false);
  });
  it('accepts IGES in the file input', () => {
    expect(UPLOAD_ACCEPT).toContain('.igs');
    expect(UPLOAD_ACCEPT).toContain('.iges');
  });
  it('adds an open-surface warning only when missing', () => {
    expect(cadWarnings(base)).toEqual(base.warnings);
    const open = { ...base, closed: false, remaining_boundary_edges: 16 };
    expect(cadWarnings(open).at(-1)).toContain('EFIE');
    const withMsg = { ...open, warnings: ['Yüzey kapalı değil (16 sınır kenarı): CFIE kullanılamaz, EFIE seçilecek'] };
    expect(cadWarnings(withMsg)).toHaveLength(1);
  });
  it('sums the filled hole perimeters', () => {
    expect(filledPerimeter(base)).toBeCloseTo(1.5);
  });
});
