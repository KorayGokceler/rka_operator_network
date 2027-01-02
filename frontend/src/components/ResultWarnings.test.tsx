import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { notConverged, ResultWarnings } from './ResultWarnings';
import { buildCsv, seriesFromResponse } from '../lib/rcsSeries';
import type { RcsResponse } from '../api/types';

describe('ResultWarnings', () => {
  it('shows nothing for a clean result and words the codes', () => {
    const { container, rerender } = render(<ResultWarnings warnings={[]} />);
    expect(container).toBeEmptyDOMElement();
    rerender(
      <ResultWarnings
        warnings={[
          { code: 'not_converged', count: 2, total: 8, tolerance: 0.001, worst_residual: 0.2, indices: [1, 3], excitations: [{ index: 1, theta_deg: 0, phi_deg: 90, polarization: 'phi', residual: 0.2 }] },
          { code: 'mesh_coarse', max_edge_wavelengths: 0.2, limit: 0.125 },
        ]}
      />,
    );
    expect(screen.getByTestId('result-warnings')).toHaveTextContent('8 uyarımın 2 tanesi yakınsamadı');
    expect(screen.getByTestId('result-warnings')).toHaveTextContent('θ=0° φ=90° (φ) ve 1 tane daha');
    expect(screen.getByTestId('result-warnings')).toHaveTextContent('λ/5');
  });

  it('makes a result that did not converge stand out and says what to do', () => {
    const base = { code: 'not_converged' as const, count: 1, total: 2, tolerance: 0.001, worst_residual: 0.2, indices: [1], excitations: [] };
    const { rerender } = render(<ResultWarnings warnings={[{ ...base, advice: 'direct' }]} />);
    expect(screen.getByRole('alert')).toHaveTextContent('Sonuç güvenilir değil');
    expect(screen.getByRole('alert')).toHaveTextContent('Çözücü tipini Doğrudan (LU), yöntemi Otomatik yapıp yeniden çözün');
    rerender(<ResultWarnings warnings={[base]} />); // checked by an earlier version
    expect(screen.getByRole('alert')).toHaveTextContent('Maks. iterasyon değerini artırıp');
    rerender(<ResultWarnings warnings={[{ code: 'open_mesh', boundary_edges: 3 }]} />);
    expect(screen.queryByRole('alert')).toBeNull();

    expect(notConverged({ status: 'completed', warnings: [base] })).toBe(true);
    expect(notConverged({ status: 'completed', warnings: [{ code: 'mock_solver' }] })).toBe(false);
    expect(notConverged({ status: 'completed' })).toBe(false);
  });

  it('marks the affected samples of a curve and of the exported table', () => {
    const r: RcsResponse = { mode: 'monostatic', frequency_hz: 1e9, tx: 'theta', rx: 'theta', theta_deg: [0, 10, 20], phi_deg: [0, 0, 0], sigma_m2: [1, 1, 1], sigma_dbsm: [0, 0, 0], unconverged: [1] };
    const s = seriesFromResponse(r);
    expect(s.bad).toEqual([1]);
    const lines = buildCsv('theta_deg', [s]).trim().split('\n');
    expect(lines[0]).toBe('theta_deg,sigma_dbsm_theta_theta,sigma_m2_theta_theta,not_converged_theta_theta');
    expect(lines[2].endsWith(',1')).toBe(true);
    expect(seriesFromResponse({ ...r, unconverged: [] }).bad).toBeUndefined();
  });
});
