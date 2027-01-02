import { useT } from '../i18n';
import type { Job, ResultWarning } from '../api/types';
import { formatNumber } from '../lib/format';

/** Angles named in a warning; more are only counted. */
const SHOWN = 4;

/** A job that ended normally but has excitations above the tolerance: it must not look like a clean result. */
export const notConverged = (job: Pick<Job, 'status' | 'warnings'>): boolean =>
  job.status === 'completed' && !!job.warnings?.some((w) => w.code === 'not_converged');

/** What a reader has to know before using the numbers of a job (backend/app/results_checks.py). */
export function ResultWarnings({ warnings, className }: { warnings?: ResultWarning[]; className?: string }) {
  const T = useT().results.warnings;
  if (!warnings?.length) return null;
  const line = (w: ResultWarning): string => {
    switch (w.code) {
      case 'not_converged': {
        const angles = w.excitations.slice(0, SHOWN).map((e) => `θ=${e.theta_deg}° φ=${e.phi_deg}° (${e.polarization === 'theta' ? 'θ' : 'φ'})`);
        const more = w.count - angles.length;
        return `${T.notConverged(w.count, w.total)} ${angles.join(', ')}${more > 0 ? ` ${T.more(more)}` : ''}. ${T.residual(formatNumber(w.worst_residual, 2), formatNumber(w.tolerance, 2))}`;
      }
      case 'mesh_coarse':
        return T.meshCoarse(formatNumber(1 / w.max_edge_wavelengths, 2));
      case 'open_mesh':
        return T.openMesh(w.boundary_edges);
      case 'sensitive':
        return T.sensitive;
      case 'mock_solver':
        return T.mockSolver;
      default:
        return T.checkFailed;
    }
  };
  return (
    <div className={`result-warnings ${className ?? ''}`} role={warnings.some((w) => w.code === 'not_converged') ? 'alert' : 'status'} data-testid="result-warnings">
      {warnings.map((w) => (
        <div key={w.code} className={`alert ${w.code === 'not_converged' ? 'strong' : ''} ${w.code === 'not_converged' || w.code === 'mock_solver' ? 'err' : ''}`} data-code={w.code}>
          <span aria-hidden="true">⚠</span>
          {w.code === 'not_converged' ? (
            <span>
              <strong>{T.unreliable}.</strong> {line(w)} <strong>{T.todo}</strong> {T.advice[w.advice ?? 'max_iter']}
            </span>
          ) : (
            <span>{line(w)}</span>
          )}
        </div>
      ))}
    </div>
  );
}
