import { bt, useT } from '../i18n';
import type { CadReport } from '../api/types';
import { cadWarnings, filledPerimeter } from '../lib/cad';
import { formatLength, formatNumber } from '../lib/format';
import { KV, Panel } from './ui';

/** Summary of the STEP/IGES import: healing tolerance, filled holes, closed/open, warnings. */
export function CadReportPanel({ report }: { report: CadReport }) {
  const i18n = useT();
  const c = i18n.geometry.cad;
  const warnings = cadWarnings(report);
  const items: [string, React.ReactNode][] = [
    [c.format, `${report.format} · ${bt(report.units_note)}`],
    [c.tolerance, report.tolerance_mm == null ? c.plain : `${formatNumber(report.tolerance_mm, 3)} ${c.mm}`],
    [c.attempts, String(report.attempts.length)],
    [c.solids, String(report.n_solids)],
  ];
  if (report.fused_solids > 0) items.push([c.fused, String(report.fused_solids)]);
  items.push([
    c.filled,
    report.n_filled_holes > 0
      ? `${report.n_filled_holes} (Σ ${formatLength(filledPerimeter(report))})`
      : String(report.n_filled_holes),
  ]);
  if (report.non_manifold_edges > 0) items.push([c.nonManifold, String(report.non_manifold_edges)]);
  if (!report.closed) items.push([c.remaining, String(report.remaining_boundary_edges)]);
  items.push([
    c.surface,
    <span key="s" className={`badge ${report.closed ? 'ok' : 'warn'}`} data-testid="cad-closed">
      {report.closed ? c.closed : c.open}
    </span>,
  ]);
  items.push([c.seconds, `${formatNumber(report.seconds, 3)} ${i18n.common.seconds}`]);
  const tm = report.timings;
  if (tm) {
    const parts = (['import', 'heal', 'mesh', 'repair'] as const)
      .filter((k) => typeof tm[k] === 'number')
      .map((k) => `${i18n.geometry.cad.stageNames[k]} ${formatNumber(tm[k]!, 3)}`);
    if (parts.length) items.push([c.timings, <span key="t" className="mono" data-testid="cad-timings">{parts.join(' · ')} {i18n.common.seconds}</span>]);
  }
  if (report.from_cache) items.push([c.fromCache, i18n.common.yes]);
  return (
    <Panel title={c.title}>
      <div className="stack" style={{ gap: 10 }} data-testid="cad-report">
        <KV items={items} />
        {warnings.length > 0 && (
          <div className="stack" style={{ gap: 6 }} aria-label={c.warnings}>
            {warnings.map((w, i) => (
              <div key={i} className="alert">
                <span>⚠</span>
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </Panel>
  );
}
