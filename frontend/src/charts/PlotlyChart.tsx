import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import type { Config, Data, Layout, PlotHoverEvent } from 'plotly.js';
import { useUi, type Theme } from '../store/ui';
import { Loading } from '../components/ui';

type PlotlyModule = typeof import('plotly.js-dist-min');

let plotlyPromise: Promise<PlotlyModule> | null = null;
export function loadPlotly(): Promise<PlotlyModule> {
  if (!plotlyPromise) {
    plotlyPromise = import('plotly.js-dist-min').then((m) => ((m as unknown as { default?: PlotlyModule }).default ?? m) as PlotlyModule);
  }
  return plotlyPromise;
}

export const PLOT_COLORS: Record<Theme, { paper: string; text: string; dim: string; grid: string; series: string[]; ref: string }> = {
  dark: {
    paper: '#141c2d',
    text: '#dde6f3',
    dim: '#8b9cb5',
    grid: 'rgba(139,156,181,0.18)',
    series: ['#4fb3ff', '#ff9f43', '#3ecf8e', '#c58bff'],
    ref: '#ff6b81',
  },
  light: {
    paper: '#ffffff',
    text: '#17233a',
    dim: '#566a88',
    grid: 'rgba(60,80,120,0.15)',
    series: ['#1a73d9', '#e07b12', '#17935f', '#8b4fd8'],
    ref: '#d6334f',
  },
};

export function baseLayout(theme: Theme): Partial<Layout> {
  const c = PLOT_COLORS[theme];
  const axis = {
    gridcolor: c.grid,
    zerolinecolor: c.grid,
    linecolor: c.grid,
    tickfont: { color: c.dim, size: 11 },
    titlefont: { color: c.dim, size: 12 },
  };
  return {
    paper_bgcolor: c.paper,
    plot_bgcolor: c.paper,
    font: { color: c.text, family: 'Inter, system-ui, sans-serif', size: 12 },
    margin: { l: 62, r: 18, t: 14, b: 48 },
    xaxis: axis,
    yaxis: axis,
    legend: { orientation: 'h', y: -0.22, font: { color: c.text, size: 12 } },
    hoverlabel: { font: { size: 12 } },
    autosize: true,
  } as Partial<Layout>;
}

export interface PlotlyHandle {
  toPng: (filename: string, width?: number, height?: number) => Promise<void>;
}

export interface HoverInfo {
  curveName: string;
  x: number;
  y: number;
}

export const PlotlyChart = forwardRef<
  PlotlyHandle,
  {
    data: Data[];
    layout?: Partial<Layout>;
    height?: number;
    onHover?: (info: HoverInfo | null) => void;
    testId?: string;
  }
>(function PlotlyChart({ data, layout, height = 380, onHover, testId }, ref) {
  const host = useRef<HTMLDivElement>(null);
  const theme = useUi((s) => s.theme);
  const [ready, setReady] = useState(false);
  const hoverRef = useRef(onHover);
  hoverRef.current = onHover;

  useImperativeHandle(ref, () => ({
    toPng: async (filename, width = 1400, ht = 800) => {
      const P = await loadPlotly();
      if (host.current) await P.downloadImage(host.current, { format: 'png', filename, width, height: ht });
    },
  }));

  useEffect(() => {
    let cancelled = false;
    const el = host.current;
    if (!el) return;
    void loadPlotly().then(async (P) => {
      if (cancelled || !host.current) return;
      const base = baseLayout(theme);
      const merged: Partial<Layout> = {
        ...base,
        ...layout,
        xaxis: { ...base.xaxis, ...layout?.xaxis },
        yaxis: { ...base.yaxis, ...layout?.yaxis },
        height,
      };
      const config: Partial<Config> = { displaylogo: false, responsive: true, displayModeBar: 'hover', modeBarButtonsToRemove: ['lasso2d', 'select2d', 'toImage'] };
      await P.react(host.current, data, merged, config);
      if (cancelled) return;
      setReady(true);
      const gd = host.current as unknown as {
        on?: (ev: string, cb: (e: PlotHoverEvent) => void) => void;
        removeAllListeners?: (ev: string) => void;
      };
      gd.removeAllListeners?.('plotly_hover');
      gd.removeAllListeners?.('plotly_unhover');
      gd.on?.('plotly_hover', (e: PlotHoverEvent) => {
        const p = e.points?.[0];
        if (p && hoverRef.current) {
          const pt = p as unknown as { x: number; y: number; theta?: number; r?: number };
          hoverRef.current({
            curveName: String(p.data?.name ?? ''),
            x: typeof pt.theta === 'number' ? pt.theta : Number(pt.x),
            y: typeof pt.r === 'number' ? pt.r : Number(pt.y),
          });
        }
      });
      gd.on?.('plotly_unhover', () => hoverRef.current?.(null));
    });
    return () => {
      cancelled = true;
    };
  }, [data, layout, height, theme]);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      void loadPlotly().then((P) => {
        if (host.current && host.current.querySelector('.plotly')) P.Plots.resize(host.current);
      });
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      void loadPlotly().then((P) => {
        if (el) P.purge(el);
      });
    };
  }, []);

  return (
    <div style={{ position: 'relative', minHeight: height }}>
      <div ref={host} className="plot-host" data-testid={testId} data-ready={ready ? '1' : '0'} />
      {!ready && (
        <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <Loading />
        </div>
      )}
    </div>
  );
});
