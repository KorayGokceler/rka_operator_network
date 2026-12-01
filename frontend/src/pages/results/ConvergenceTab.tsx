import { useMemo, useState } from 'react';
import type { Data, Layout } from 'plotly.js';
import { tr } from '../../i18n/tr';
import { useConvergence } from '../../api/hooks';
import { Field, Loading, Panel, Toggle } from '../../components/ui';
import { PLOT_COLORS, PlotlyChart } from '../../charts/PlotlyChart';
import { useUi } from '../../store/ui';
import { pickAxis, uniqueSorted } from '../../lib/rcsSeries';
import { polPairLabel } from '../../lib/rcs';
import type { TabProps } from './common';

export function ConvergenceTab({ job }: TabProps) {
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
    data.push({ x: [1, maxIt], y: [tol, tol], type: 'scatter', mode: 'lines', name: tr.results.convergence.tolerance, line: { color: colors.ref, dash: 'dash', width: 1.5 }, hoverinfo: 'skip' });
    const layout: Partial<Layout> = {
      xaxis: { title: { text: tr.results.convergence.axisIter }, rangemode: 'tozero' },
      yaxis: { title: { text: tr.results.convergence.axisRes }, type: 'log', exponentformat: 'power' },
      showlegend: false,
    };
    return { data, layout };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [exs, mode, sel, theme, tol]);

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
      xaxis: { title: { text: axis === 'phi' ? 'Gelme açısı φ (°)' : tr.results.convergence.axisAngle } },
      yaxis: { title: { text: tr.results.convergence.axisIters }, rangemode: 'tozero' },
    };
    return { data, layout };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [exs, theme]);

  const stats = useMemo(() => {
    if (!exs.length) return null;
    const its = exs.map((e) => e.iterations);
    return { avg: its.reduce((a, b) => a + b, 0) / its.length, max: Math.max(...its) };
  }, [exs]);

  if (conv.isLoading) return <Loading text={tr.results.convergence.loading} />;
  if (!conv.data) return null;

  return (
    <div className="stack">
      <div className="grid-2" style={{ alignItems: 'start' }}>
        <Panel
          title={tr.results.convergence.residuals}
          actions={
            <Toggle value={mode} onChange={setMode} options={[{ value: 'all', label: tr.results.convergence.all }, { value: 'selected', label: tr.results.convergence.selected }]} />
          }
        >
          <div className="stack" style={{ gap: 10 }}>
            {mode === 'selected' && (
              <Field label={`${tr.results.convergence.excitation}: #${sel} — θ=${exs[sel]?.theta_deg}°, φ=${exs[sel]?.phi_deg}°, ${exs[sel]?.polarization}`}>
                <input type="range" min={0} max={Math.max(0, exs.length - 1)} value={sel} onChange={(e) => setSel(Number(e.target.value))} aria-label={tr.results.convergence.excitation} />
              </Field>
            )}
            <PlotlyChart data={residualPlot.data} layout={residualPlot.layout} height={360} testId="conv-residuals" />
          </div>
        </Panel>
        <Panel
          title={tr.results.convergence.iterations}
          actions={
            stats && (
              <span className="small muted mono">
                {tr.results.convergence.avg}: {stats.avg.toFixed(1)} · {tr.results.convergence.maxIters}: {stats.max}
              </span>
            )
          }
        >
          <PlotlyChart data={iterPlot.data} layout={iterPlot.layout} height={360} testId="conv-iters" />
        </Panel>
      </div>
    </div>
  );
}
