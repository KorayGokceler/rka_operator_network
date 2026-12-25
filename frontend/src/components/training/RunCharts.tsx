import { lazy, Suspense, useCallback, useMemo } from 'react';
import type { Data, Layout } from 'plotly.js';
import { useT } from '../../i18n';
import type { RunMetrics } from '../../api/training';
import { lossComponents, points } from '../../lib/training';
import { useUi } from '../../store/ui';
import { PLOT_COLORS } from '../../charts/PlotlyChart';
import { Loading } from '../ui';

const PlotlyChart = lazy(() => import('../../charts/PlotlyChart').then((m) => ({ default: m.PlotlyChart })));

const EXTRA = ['#e8c547', '#ff6b81', '#7fd1d1', '#b0b0b0'];

function Chart(props: { data: Data[]; layout: Partial<Layout>; height?: number; testId?: string; title: string; hint?: string }) {
  return (
    <div className="tr-chart">
      <div className="tr-chart-title">
        <span>{props.title}</span>
        {props.hint && <span className="small faint">{props.hint}</span>}
      </div>
      <Suspense fallback={<Loading />}>
        <PlotlyChart data={props.data} layout={props.layout} height={props.height ?? 280} testId={props.testId} />
      </Suspense>
    </div>
  );
}

/** Loss (train vs val), per-component breakdown, validation metrics and learning rate of one run. */
export function RunCharts({ m, logY }: { m: RunMetrics; logY: boolean }) {
  const t = useT().training;
  const theme = useUi((s) => s.theme);
  const colors = useMemo(() => [...PLOT_COLORS[theme].series, ...EXTRA], [theme]);

  const lay = useCallback(
    (ytitle: string, log = logY): Partial<Layout> => ({
        margin: { l: 58, r: 14, t: 8, b: 44 },
        xaxis: { title: { text: t.axisStep } },
        yaxis: { title: { text: ytitle }, type: log ? 'log' : 'linear', exponentformat: 'power' },
        legend: { orientation: 'h', y: -0.28 },
        hovermode: 'x unified',
    }),
    [logY, t],
  );

  const loss = useMemo<Data[]>(() => {
    const tr_ = points(m.train.step, m.train.series.total ?? m.train.series.loss);
    // val/total = the train/total formula (current term included). val/loss lacks the current term (the val loader
    // has no coefficients): drawn apart, only for the validations without val/total (runs / rows before it existed).
    const vt = m.val.series.total;
    const va = points(m.val.step, vt);
    const old = points(m.val.step, (m.val.series.loss ?? []).map((v, i) => (vt?.[i] != null ? null : v)));
    const out: Data[] = [];
    if (tr_.x.length)
      out.push({ ...tr_, name: t.train, type: 'scatter', mode: 'lines', line: { color: colors[0], width: 1.6 } });
    if (va.x.length)
      out.push({
        ...va,
        name: t.val,
        type: 'scatter',
        mode: 'lines+markers',
        line: { color: colors[1], width: 2 },
        marker: { size: 6 },
      });
    if (old.x.length)
      out.push({
        ...old,
        name: va.x.length || m.val.series.coef_rel ? t.valNoCoef : t.val,
        type: 'scatter',
        mode: 'markers',
        marker: { size: 6, color: colors[1], symbol: 'circle-open' },
      });
    return out;
  }, [m, colors, t]);

  const comps = useMemo(() => lossComponents(m.train, m.val), [m]);
  const compData = useMemo<Data[]>(() => {
    const out: Data[] = [];
    comps.forEach((c, i) => {
      const color = colors[i % colors.length];
      const label = t.comp[c] ?? c;
      const a = points(m.train.step, m.train.series[c]);
      const b = points(m.val.step, m.val.series[c]);
      if (a.x.length)
        out.push({ ...a, name: `${label} · ${t.train}`, legendgroup: c, type: 'scatter', mode: 'lines', line: { color, width: 1.5 } });
      if (b.x.length)
        out.push({
          ...b,
          name: `${label} · ${t.val}`,
          legendgroup: c,
          type: 'scatter',
          mode: 'lines+markers',
          line: { color, width: 2, dash: 'dash' },
          marker: { size: 5 },
        });
    });
    return out;
  }, [comps, m, colors, t]);

  const cr = useMemo(() => points(m.val.step, m.val.series.coef_rel), [m]);
  const ct = useMemo(() => points(m.train.step, m.train.series.coef_rel), [m]);
  const rd = useMemo(() => points(m.val.step, m.val.series.rms_db), [m]);
  const valData = useMemo<Data[]>(() => {
    const out: Data[] = [];
    if (cr.x.length)
      out.push({
        x: cr.x,
        y: cr.y.map((v) => 100 * v),
        name: `${t.metric.coef_rel} · ${t.val}`,
        legendgroup: 'coef_rel',
        type: 'scatter',
        mode: 'lines+markers',
        line: { color: colors[2], width: 2 },
      });
    if (cr.x.length && ct.x.length)     // the same error on the training batches (raw weights, augmented)
      out.push({
        x: ct.x,
        y: ct.y.map((v) => 100 * v),
        name: `${t.metric.coef_rel} · ${t.train}`,
        legendgroup: 'coef_rel',
        type: 'scatter',
        mode: 'lines',
        line: { color: colors[2], width: 1.2, dash: 'dot' },
        opacity: 0.75,
      });
    if (rd.x.length)
      out.push({
        ...rd,
        name: t.metric.rms_db,
        type: 'scatter',
        mode: 'lines+markers',
        yaxis: cr.x.length ? 'y2' : 'y',
        line: { color: colors[3], width: 2 },
      });
    return out;
  }, [cr, ct, rd, colors, t]);
  const valLayout = useMemo<Partial<Layout>>(() => {
    const hasBoth = cr.x.length > 0 && rd.x.length > 0;
    const title = cr.x.length ? t.metric.coef_rel : t.metric.rms_db;
    const base = lay(title, false);
    return {
      ...base,
      yaxis: { ...base.yaxis, title: { text: title } },
      ...(hasBoth
        ? {
            yaxis2: { title: { text: t.metric.rms_db }, overlaying: 'y', side: 'right', showgrid: false, color: colors[3] },
            margin: { l: 58, r: 58, t: 8, b: 44 },
          }
        : {}),
    } as Partial<Layout>;
  }, [lay, cr, rd, colors, t]);

  const lrData = useMemo<Data[]>(
    () =>
      m.lr.step.length
        ? [{ x: m.lr.step, y: m.lr.value, name: 'lr', type: 'scatter', mode: 'lines', line: { color: colors[0], width: 1.5 } }]
        : [],
    [m, colors],
  );

  const lossLayout = useMemo(() => lay(t.axisLoss), [lay, t]);
  const compLayout = useMemo(() => lay(t.axisLoss), [lay, t]);
  const lrLayout = useMemo(() => ({ ...lay('lr', false), showlegend: false }), [lay]);

  if (!loss.length && !valData.length) return <div className="empty">{t.noMetrics}</div>;
  return (
    <div className="tr-charts">
      <Chart title={t.lossChart} data={loss} layout={lossLayout} testId="chart-loss" />
      {valData.length > 0 && <Chart title={t.valChart} hint={cr.x.length && ct.x.length ? t.valHint : undefined} data={valData} layout={valLayout} testId="chart-val" />}
      {compData.length > 0 && (
        <Chart title={t.compChart} hint={t.compHint} data={compData} layout={compLayout} height={320} testId="chart-comp" />
      )}
      {lrData.length > 0 && <Chart title={t.lrChart} data={lrData} layout={lrLayout} height={200} testId="chart-lr" />}
    </div>
  );
}
