import { useMemo } from 'react';
import type { Data, Layout } from 'plotly.js';
import { PLOT_COLORS, PlotlyChart } from '../../charts/PlotlyChart';
import { SCENE } from '../../three/palette';
import { useUi } from '../../store/ui';
import { useT } from '../../i18n';
import type { DemoRcsCut } from '../../api/demo';
import { interpAt } from '../../lib/demo';

/** Monostatic σ(φ) cut of the model (co / cross polarisation), the nearest dataset design, and a marker at φ. */
export function RcsCutChart(props: {
  model: DemoRcsCut | null;
  truth: DemoRcsCut | null;
  /** cut of the design the user keeps as reference */
  pinned?: DemoRcsCut | null;
  truthLabel?: string;
  phiDeg: number;
  /** single angles of the solver (a data set that has only some of them), drawn as points */
  points?: Pick<DemoRcsCut, 'phi_deg' | 'co_dbsm'> | null;
  /** fixed φ axis, for a cut that is still being filled in */
  phiRange?: [number, number];
  view: 'polar' | 'cartesian';
  height?: number;
  /** click on the curve: φ in degrees */
  onPick?: (phiDeg: number) => void;
}) {
  const T = useT().demo;
  const theme = useUi((s) => s.theme);
  const { model, truth, pinned, phiDeg, view, points } = props;
  const [phiLo, phiHi] = props.phiRange ?? [null, null];
  const plot = useMemo(() => {
    const c = PLOT_COLORS[theme];
    const series: { name: string; x: number[]; y: (number | null)[]; color: string; dash?: string; width: number; hidden?: boolean }[] = [];
    if (pinned) series.push({ name: T.pinned, x: pinned.phi_deg, y: pinned.co_dbsm, color: SCENE[theme].soft, width: 2 });
    if (model) {
      series.push({ name: T.rcsModel, x: model.phi_deg, y: model.co_dbsm, color: c.series[0], width: 2 });
      series.push({ name: T.rcsCross, x: model.phi_deg, y: model.cross_dbsm, color: c.series[2], width: 1.4, hidden: true });
    }
    if (truth) series.push({ name: props.truthLabel ?? T.truthDefault, x: truth.phi_deg, y: truth.co_dbsm, color: c.series[1], dash: 'dash', width: 1.8 });
    const vals = [...series.filter((s) => !s.hidden).map((s) => s.y), points?.co_dbsm ?? []].flat().filter((v): v is number => v != null && Number.isFinite(v));
    const hi = vals.length ? Math.ceil((Math.max(...vals) + 2) / 5) * 5 : 0;
    const lo = vals.length ? Math.max(Math.floor(Math.min(...vals) / 5) * 5, hi - 60) : -40;
    const markerSrc = model ?? truth;
    const markerY = markerSrc ? interpAt(markerSrc.phi_deg, markerSrc.co_dbsm, phiDeg) : null;
    const minPhi = phiLo ?? Math.min(...(markerSrc?.phi_deg ?? [0]));
    const maxPhi = phiHi ?? Math.max(0, ...(markerSrc?.phi_deg ?? [0]));
    const data: Data[] = [];
    for (const s of series) {
      const line = { color: s.color, width: s.width, dash: s.dash };
      data.push(
        view === 'polar'
          ? ({ type: 'scatterpolar', mode: 'lines', theta: s.x, r: s.y, name: s.name, line, visible: s.hidden ? 'legendonly' : true, hovertemplate: '%{theta:.0f}°: %{r:.2f} dBsm' } as Data)
          : ({ type: 'scatter', mode: 'lines', x: s.x, y: s.y, name: s.name, line, visible: s.hidden ? 'legendonly' : true, hovertemplate: '%{y:.2f} dBsm' } as Data),
      );
    }
    if (points?.phi_deg.length) {
      const pt = { mode: 'markers', name: props.truthLabel ?? T.truthDefault, marker: { size: 7, color: c.series[1], symbol: 'diamond' } };
      data.push(
        view === 'polar'
          ? ({ type: 'scatterpolar', theta: points.phi_deg, r: points.co_dbsm, ...pt, hovertemplate: '%{theta:.1f}°: %{r:.2f} dBsm' } as Data)
          : ({ type: 'scatter', x: points.phi_deg, y: points.co_dbsm, cliponaxis: false, ...pt, hovertemplate: '%{y:.2f} dBsm' } as Data),
      );
    }
    if (markerY != null) {
      const mk = { size: 10, color: c.ref, symbol: 'circle', line: { color: c.paper, width: 2 } };
      data.push(
        view === 'polar'
          ? ({ type: 'scatterpolar', mode: 'markers', theta: [phiDeg], r: [markerY], name: `φ = ${phiDeg.toFixed(0)}°`, showlegend: false, marker: mk, hovertemplate: '%{theta:.0f}°: %{r:.2f} dBsm' } as Data)
          : ({ type: 'scatter', mode: 'markers', x: [phiDeg], y: [markerY], name: `φ = ${phiDeg.toFixed(0)}°`, showlegend: false, marker: mk } as Data),
      );
    }
    let layout: Partial<Layout>;
    if (view === 'polar') {
      const half = maxPhi <= 180.001;
      const ticks = Array.from({ length: half ? 7 : 12 }, (_, i) => i * 30);
      layout = {
        polar: {
          bgcolor: 'rgba(0,0,0,0)',
          domain: { x: [0, 1], y: half ? [0.12, 1] : [0.08, 1] },
          radialaxis: { range: [lo, hi], gridcolor: c.grid, linecolor: c.grid, tickfont: { color: c.dim, size: 10 }, ticksuffix: ' dB', angle: 90, tickangle: 90, nticks: 5 },
          angularaxis: {
            direction: 'counterclockwise',
            rotation: 0,
            gridcolor: c.grid,
            linecolor: c.grid,
            tickfont: { color: c.dim, size: 10 },
            tickmode: 'array',
            tickvals: ticks,
            ticktext: ticks.map((t) => `${t}°`),
          },
          sector: half ? [0, 180] : [0, 360],
        },
        margin: { l: 20, r: 20, t: 24, b: 0 },
        legend: { orientation: 'h', y: 0, yanchor: 'bottom', x: 0.5, xanchor: 'center', font: { color: c.text, size: 11 } },
      } as Partial<Layout>;
    } else {
      layout = {
        xaxis: { title: { text: T.phiAxis }, range: [minPhi, maxPhi], zeroline: false },
        yaxis: { title: { text: T.rcsAxis }, range: [lo, hi], zeroline: false },
        shapes: [{ type: 'line', x0: phiDeg, x1: phiDeg, yref: 'paper', y0: 0, y1: 1, line: { color: c.ref, width: 1.5 } }],
        hovermode: 'x unified',
      } as Partial<Layout>;
    }
    return { data, layout };
  }, [model, truth, pinned, points, phiLo, phiHi, props.truthLabel, phiDeg, view, theme, T]);
  return <PlotlyChart data={plot.data} layout={plot.layout} height={props.height ?? 360} testId="demo-rcs-chart" onClick={props.onPick ? (h) => props.onPick!(h.x) : undefined} />;
}
