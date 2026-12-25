import { lazy, Suspense, useMemo } from 'react';
import type { Data, Layout } from 'plotly.js';
import { useT } from '../../i18n';
import { useSystemUsage, type SystemUsage as Usage } from '../../api/training';
import { formatBytes } from '../../lib/format';
import { Loading, Panel } from '../ui';
import { useUi } from '../../store/ui';
import { PLOT_COLORS } from '../../charts/PlotlyChart';

const PlotlyChart = lazy(() => import('../../charts/PlotlyChart').then((m) => ({ default: m.PlotlyChart })));

function level(p: number | null | undefined): string {
  if (p == null) return '';
  return p >= 90 ? 'hot' : p >= 70 ? 'warm' : '';
}

export function Meter(props: { label: string; percent: number | null | undefined; detail?: string; testId?: string }) {
  const i18n = useT();
  const p = props.percent;
  return (
    <div className="tr-meter" data-testid={props.testId}>
      <div className="tr-meter-head">
        <span className="small muted">{props.label}</span>
        <span className="mono tr-meter-val">{p == null ? '—' : i18n.percent(p.toFixed(0))}</span>
      </div>
      <div className={`tr-meter-bar ${level(p)}`}>
        <div style={{ width: `${Math.max(0, Math.min(100, p ?? 0))}%` }} />
      </div>
      {props.detail && <div className="small faint mono">{props.detail}</div>}
    </div>
  );
}

function HistoryChart({ u }: { u: Usage }) {
  const t = useT().training;
  const theme = useUi((s) => s.theme);
  const c = PLOT_COLORS[theme];
  const data = useMemo<Data[]>(() => {
    const h = u.history;
    if (!h.length) return [];
    const now = h[h.length - 1].t;
    const x = h.map((s) => s.t - now);
    const out: Data[] = [
      { x, y: h.map((s) => s.cpu), name: 'CPU', type: 'scatter', mode: 'lines', line: { color: c.series[0], width: 2 } },
      { x, y: h.map((s) => s.mem), name: 'RAM', type: 'scatter', mode: 'lines', line: { color: c.series[2], width: 1.5, dash: 'dot' } },
    ];
    const n = Math.max(0, ...h.map((s) => s.gpu.length));
    for (let i = 0; i < n; i++) {
      out.push({ x, y: h.map((s) => s.gpu[i] ?? null), name: `GPU${n > 1 ? i : ''}`, type: 'scatter', mode: 'lines',
        line: { color: c.series[1], width: 2 } });
      out.push({ x, y: h.map((s) => s.gpu_mem[i] ?? null), name: `GPU${n > 1 ? i : ''} ${t.gpuMem.toLowerCase()}`,
        type: 'scatter', mode: 'lines', line: { color: c.series[3], width: 1.5, dash: 'dot' } });
    }
    return out;
  }, [u.history, c, t]);
  const layout = useMemo<Partial<Layout>>(
    () => ({
      margin: { l: 40, r: 10, t: 6, b: 34 },
      xaxis: { title: { text: t.secondsAgo }, range: [-300, 0] },
      yaxis: { range: [0, 100], ticksuffix: '%' },
      legend: { orientation: 'h', y: -0.35 },
    }),
    [t],
  );
  if (!data.length) return null;
  return (
    <Suspense fallback={<Loading />}>
      <PlotlyChart data={data} layout={layout} height={190} testId="usage-history" />
    </Suspense>
  );
}

/** Server CPU / RAM / GPU usage, polled every ~2 s while the page is visible. */
export function SystemUsagePanel() {
  const t = useT().training;
  const i18n = useT();
  const q = useSystemUsage();
  const u = q.data;
  return (
    <Panel title={t.system} actions={u ? <span className="small faint">{u.gpu_source ?? ''}</span> : undefined}>
      {!u && q.isLoading && <Loading />}
      {u && (
        <div className="tr-usage">
          <div className="tr-usage-meters">
            <Meter
              label={`${t.cpuTotal} · ${i18n.training.hwCores(u.cpu_count)}`}
              percent={u.cpu_percent}
              detail={u.load_avg ? `${t.load} ${u.load_avg.map((x) => x.toFixed(1)).join(' ')}` : undefined}
              testId="usage-cpu"
            />
            <Meter
              label={t.ram}
              percent={u.memory.total_bytes ? (100 * (u.memory.used_bytes ?? 0)) / u.memory.total_bytes : null}
              detail={`${formatBytes(u.memory.used_bytes)} / ${formatBytes(u.memory.total_bytes)}`}
            />
            {u.gpus.map((g) => (
              <div key={g.index} className="tr-gpu" data-testid="usage-gpu">
                <div className="small" style={{ fontWeight: 600 }}>
                  {g.name}
                </div>
                <Meter label={t.gpuUtil} percent={g.util_percent} />
                <Meter
                  label={t.gpuMem}
                  percent={g.memory_total_bytes ? (100 * (g.memory_used_bytes ?? 0)) / g.memory_total_bytes : null}
                  detail={`${formatBytes(g.memory_used_bytes)} / ${formatBytes(g.memory_total_bytes)}`}
                />
                <div className="small faint mono">
                  {g.temperature_c != null && `${t.temp} ${g.temperature_c.toFixed(0)} °C`}
                  {g.power_w != null &&
                    ` · ${t.power} ${g.power_w.toFixed(0)}${g.power_limit_w ? ` / ${g.power_limit_w.toFixed(0)}` : ''} W`}
                </div>
              </div>
            ))}
            {u.gpus.length === 0 && <div className="small faint">{t.noGpu}</div>}
            {u.per_core_percent.length > 1 && (
              <div>
                <div className="small muted" style={{ marginBottom: 4 }}>
                  {t.perCore}
                </div>
                <div className="tr-cores" title={u.per_core_percent.map((p) => p.toFixed(0)).join(' · ')}>
                  {u.per_core_percent.map((p, i) => (
                    <div key={i} className={`tr-core ${level(p)}`}>
                      <div style={{ height: `${Math.max(2, Math.min(100, p))}%` }} />
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
          <div className="tr-usage-chart">
            <div className="small muted">{t.history}</div>
            <HistoryChart u={u} />
          </div>
        </div>
      )}
    </Panel>
  );
}
