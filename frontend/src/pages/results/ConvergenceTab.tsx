import { useMemo, useState } from 'react';
import type { Data, Layout } from 'plotly.js';
import { useT } from '../../i18n';
import { useConvergence } from '../../api/hooks';
import { Field, Loading, Panel, Toggle } from '../../components/ui';
import { PLOT_COLORS, PlotlyChart } from '../../charts/PlotlyChart';
import { useUi } from '../../store/ui';
import { pickAxis, uniqueSorted } from '../../lib/rcsSeries';
import { finalResidual, isDirectSolver, residualLogRange } from '../../lib/convergence';
import { formatNumber } from '../../lib/format';
import { polPairLabel } from '../../lib/rcs';
import type { TabProps } from './common';

export function ConvergenceTab({ job, frame }: TabProps) {
  const i18n = useT();
  const theme = useUi((s) => s.theme);
  const conv = useConvergence(job.id);
  const [mode, setMode] = useState<'all' | 'selected'>('all');
  const [sel, setSel] = useState(0);
  const colors = PLOT_COLORS[theme];
  const tol = job.config.solver.tol;

  const exs = useMemo(() => conv.data?.excitations ?? [], [conv.data]);

  const residualPlot = useMemo(() => {
    const data: Data[] = [];
    if (mode === 'all') {
      const maxTraces = 150;
      const stride = Math.max(1, Math.ceil(exs.length / maxTraces));
      for (let i = 0; i < exs.length; i += stride) {
        const e = exs[i];
        data.push({
          x: e.residuals.map((_, k) => k + 1),
          y: e.residuals,
          type: 'scatter',
          mode: 'lines',
          name: `#${e.index}`,
          line: { color: e.polarization === 'theta' ? colors.series[0] : colors.series[1], width: 1 },
          opacity: 0.45,
          hovertemplate: `#${e.index} θ=${e.theta_deg}° φ=${e.phi_deg}°: %{y:.2e}<extra></extra>`,
        });
      }
    } else {
      const e = exs.find((x) => x.index === sel);
      if (e) {
        data.push({
          x: e.residuals.map((_, k) => k + 1),
          y: e.residuals,
          type: 'scatter',
          mode: 'lines+markers',
          name: `#${e.index}`,
          line: { color: colors.series[0], width: 2 },
          marker: { size: 5 },
        });
      }
    }
    const maxIt = Math.max(2, ...exs.map((e) => e.residuals.length));
    data.push({ x: [1, maxIt], y: [tol, tol], type: 'scatter', mode: 'lines', name: i18n.results.convergence.tolerance, line: { color: colors.ref, dash: 'dash', width: 1.5 }, hoverinfo: 'skip' });
    const layout: Partial<Layout> = {
      xaxis: { title: { text: i18n.results.convergence.axisIter }, rangemode: 'tozero' },
      yaxis: { title: { text: i18n.results.convergence.axisRes }, type: 'log', exponentformat: 'power' },
      showlegend: false,
    };
    return { data, layout };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- colors follow theme; the plot is rebuilt when theme changes
  }, [exs, mode, sel, theme, tol, i18n]);

  const iterPlot = useMemo(() => {
    const axis = pickAxis(exs.map((e) => e.theta_deg), exs.map((e) => e.phi_deg));
    const key = (e: (typeof exs)[number]) => (axis === 'phi' ? e.phi_deg : e.theta_deg);
    const data: Data[] = [];
    const phis = uniqueSorted(exs.map((e) => e.phi_deg));
    for (const pol of ['theta', 'phi'] as const) {
      const pts = exs.filter((e) => e.polarization === pol);
      if (!pts.length) continue;
      // when several phi cuts exist and the axis is theta, keep the first cut for readability
      const use = axis === 'theta' && phis.length > 1 ? pts.filter((e) => e.phi_deg === phis[0]) : pts;
      data.push({
        x: use.map(key),
        y: use.map((e) => e.iterations),
        type: 'scatter',
        mode: 'lines+markers',
        name: polPairLabel(pol, pol),
        line: { color: pol === 'theta' ? colors.series[0] : colors.series[1], width: 1.5 },
        marker: { size: 4 },
      });
    }
    const layout: Partial<Layout> = {
      xaxis: { title: { text: axis === 'phi' ? i18n.results.convergence.axisPhi : i18n.results.convergence.axisAngle } },
      yaxis: { title: { text: i18n.results.convergence.axisIters }, rangemode: 'tozero' },
    };
    return { data, layout };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- colors follow theme; the plot is rebuilt when theme changes
  }, [exs, theme, i18n]);

  const direct = useMemo(() => isDirectSolver(job, exs), [job, exs]);

  // direct (LU) solver: one sampled residual per excitation -> scatter of residual vs incidence angle
  const directPlot = useMemo(() => {
    const axis = pickAxis(exs.map((e) => e.theta_deg), exs.map((e) => e.phi_deg));
    const key = (e: (typeof exs)[number]) => (axis === 'phi' ? e.phi_deg : e.theta_deg);
    const data: Data[] = [];
    for (const pol of ['theta', 'phi'] as const) {
      const pts = exs.filter((e) => e.polarization === pol && finalResidual(e) !== null);
      if (!pts.length) continue;
      data.push({
        x: pts.map(key),
        y: pts.map((e) => finalResidual(e) as number),
        type: 'scatter',
        mode: 'markers',
        name: polPairLabel(pol, pol),
        marker: { size: 8, color: pol === 'theta' ? colors.series[0] : colors.series[1], symbol: pol === 'theta' ? 'circle' : 'diamond' },
        customdata: pts.map((e) => [e.index, e.phi_deg, e.theta_deg]),
        hovertemplate: `#%{customdata[0]} θ=%{customdata[2]}° φ=%{customdata[1]}°: %{y:.2e}<extra>${polPairLabel(pol, pol)}</extra>`,
      });
    }
    const layout: Partial<Layout> = {
      xaxis: { title: { text: axis === 'phi' ? i18n.results.convergence.axisPhi : i18n.results.convergence.axisAngle } },
      yaxis: {
        title: { text: i18n.results.convergence.axisFinalRes },
        type: 'log',
        exponentformat: 'power',
        automargin: true,
        range: residualLogRange(exs.map((e) => finalResidual(e) ?? NaN))?.slice(),
      },
      showlegend: true,
      legend: { orientation: 'h', y: -0.25 },
    };
    return { data, layout };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- colors follow theme; the plot is rebuilt when theme changes
  }, [exs, theme, i18n]);

  const directStats = useMemo(() => {
    const rs = exs.map(finalResidual).filter((r): r is number => r !== null);
    if (!rs.length) return null;
    return { max: Math.max(...rs), mean: rs.reduce((a, b) => a + b, 0) / rs.length };
  }, [exs]);

  const stats = useMemo(() => {
    if (!exs.length) return null;
    const its = exs.map((e) => e.iterations);
    return { avg: its.reduce((a, b) => a + b, 0) / its.length, max: Math.max(...its) };
  }, [exs]);

  if (conv.isLoading || !conv.data)
    return frame({ stage: <div className="stage-center">{conv.isLoading ? <Loading text={i18n.results.convergence.loading} /> : <span className="muted">—</span>}</div> });

  if (direct) {
    return frame({
      scroll: true,
      stage: (
      <div className="stack" data-testid="conv-direct">
        <div className="alert info" role="note" data-testid="conv-direct-note" style={{ alignItems: 'center' }}>
          <span>
            <strong>{i18n.results.convergence.directNote}</strong>
            <br />
            <span className="muted">{i18n.results.convergence.directHint}</span>
          </span>
        </div>
        <Panel
          title={i18n.results.convergence.directResiduals}
          actions={
            directStats && (
              <span className="small muted mono">
                {i18n.results.convergence.maxRes}: {formatNumber(directStats.max, 2)} · {i18n.results.convergence.meanRes}: {formatNumber(directStats.mean, 2)}
              </span>
            )
          }
        >
          {directPlot.data.length === 0 ? (
            <div className="empty">—</div>
          ) : (
            <PlotlyChart data={directPlot.data} layout={directPlot.layout} height={360} testId="conv-direct-residuals" />
          )}
        </Panel>
      </div>
      ),
    });
  }

  return frame({
    scroll: true,
    stage: (
    <div className="stack">
        <Panel
          title={i18n.results.convergence.residuals}
          actions={
            <Toggle value={mode} onChange={setMode} options={[{ value: 'all', label: i18n.results.convergence.all }, { value: 'selected', label: i18n.results.convergence.selected }]} />
          }
        >
          <div className="stack" style={{ gap: 10 }}>
            {mode === 'selected' && (
              <Field label={`${i18n.results.convergence.excitation}: #${sel} — θ=${exs[sel]?.theta_deg}°, φ=${exs[sel]?.phi_deg}°, ${exs[sel]?.polarization}`}>
                <input type="range" min={0} max={Math.max(0, exs.length - 1)} value={sel} onChange={(e) => setSel(Number(e.target.value))} aria-label={i18n.results.convergence.excitation} />
              </Field>
            )}
            <PlotlyChart data={residualPlot.data} layout={residualPlot.layout} height={360} testId="conv-residuals" />
          </div>
        </Panel>
        <Panel
          title={i18n.results.convergence.iterations}
          actions={
            stats && (
              <span className="small muted mono">
                {i18n.results.convergence.avg}: {stats.avg.toFixed(1)} · {i18n.results.convergence.maxIters}: {stats.max}
              </span>
            )
          }
        >
          <PlotlyChart data={iterPlot.data} layout={iterPlot.layout} height={360} testId="conv-iters" />
        </Panel>
    </div>
    ),
  });
}
