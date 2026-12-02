import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import type { CadReport } from '../api/types';
import { CadReportPanel } from './CadReportPanel';

const report: CadReport = {
  format: 'IGES', units_note: 'OpenCASCADE mm → m', scale: 0.015484, model_diagonal_m: 0.33, n_solids: 0, n_faces: 166,
  healed: true, tolerance_mm: 0.2115, attempts: [], n_filled_holes: 2, filled_holes: [], max_filled_perimeter_m: 0.02,
  n_remaining_holes: 0, remaining_holes: [], remaining_boundary_edges: 0, non_manifold_edges: 0, closed: true,
  fused_solids: 0, seconds: 19.5, warnings: [],
  timings: { threads: 4, import: 1.2, heal: 16.3, mesh: 1.2, repair: 0.07, total: 18.9 },
};

describe('CadReportPanel', () => {
  it('shows per-stage timings and whether the cached healed shape was used', () => {
    const { rerender } = render(<CadReportPanel report={report} />);
    expect(screen.getByTestId('cad-timings')).toHaveTextContent('okuma 1.2');
    expect(screen.getByTestId('cad-timings')).toHaveTextContent('onarım 16.3');
    expect(screen.queryByText('Onarılmış model önbellekten kullanıldı')).toBeNull();
    rerender(<CadReportPanel report={{ ...report, from_cache: true, timings: { mesh: 1.4, repair: 0.1 } }} />);
    expect(screen.getByText('Onarılmış model önbellekten kullanıldı')).toBeInTheDocument();
    // reports of older backends have no timings
    rerender(<CadReportPanel report={{ ...report, timings: undefined }} />);
    expect(screen.queryByTestId('cad-timings')).toBeNull();
  });
});
