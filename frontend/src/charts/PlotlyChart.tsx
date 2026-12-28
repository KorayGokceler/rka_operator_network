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

export const PLOT_COLORS: Record<Theme, { paper: string; text: string; dim: string; grid: string; series: string[]; ref: string; band: string }> = {
  // paper = --bg: charts stand on the same ground as the page. series: ink first, then a colour-blind safe order
  dark: {
    paper: '#131517',
    text: '#e8e9ea',
    dim: '#9aa1a6',
    grid: 'rgba(154,161,166,0.16)',
    series: ['#e8e9ea', '#f0925a', '#4fb8a8', '#a9a0e8'],
    ref: '#4fb8a8',
    band: 'rgba(232,233,234,0.16)',
  },
  light: {
    paper: '#f3f4f4',
    text: '#16191c',
    dim: '#5a6268',
    grid: 'rgba(90,98,104,0.16)',
    series: ['#16191c', '#bf4f12', '#0b6b60', '#6a5bc0'],
    ref: '#0b6b60',
    band: 'rgba(22,25,28,0.13)',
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
    font: { color: c.text, family: "'IBM Plex Sans', system-ui, sans-serif", size: 12 },
    margin: { l: 58, r: 18, t: 34, b: 46 },
    xaxis: axis,
    yaxis: axis,
    legend: { orientation: 'h', y: 1, yanchor: 'bottom', x: 0, font: { color: c.text, size: 12 } },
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
    /** pixels, or 'fill': the height of the container */
    height?: number | 'fill';
    onHover?: (info: HoverInfo | null) => void;
    onClick?: (info: HoverInfo) => void;
    testId?: string;
  }
>(function PlotlyChart({ data, layout, height = 380, onHover, onClick, testId }, ref) {
  const host = useRef<HTMLDivElement>(null);
  const theme = useUi((s) => s.theme);
  const [ready, setReady] = useState(false);
  const hoverRef = useRef(onHover);
  hoverRef.current = onHover;
  const clickRef = useRef(onClick);
  clickRef.current = onClick;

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
        ...(height === 'fill' ? {} : { height }),
      };
      const config: Partial<Config> = { displaylogo: false, responsive: true, displayModeBar: false };
      await P.react(host.current, data, merged, config);
      if (cancelled) return;
      setReady(true);
      const gd = host.current as unknown as {
        on?: (ev: string, cb: (e: PlotHoverEvent) => void) => void;
        removeAllListeners?: (ev: string) => void;
      };
      gd.removeAllListeners?.('plotly_hover');
      gd.removeAllListeners?.('plotly_unhover');
      gd.removeAllListeners?.('plotly_click');
      const info = (e: PlotHoverEvent): HoverInfo | null => {
        const p = e.points?.[0];
        if (!p) return null;
        const pt = p as unknown as { x: number; y: number; theta?: number; r?: number };
        return {
          curveName: String(p.data?.name ?? ''),
          x: typeof pt.theta === 'number' ? pt.theta : Number(pt.x),
          y: typeof pt.r === 'number' ? pt.r : Number(pt.y),
        };
      };
      gd.on?.('plotly_hover', (e: PlotHoverEvent) => {
        const p = info(e);
        if (p) hoverRef.current?.(p);
      });
      gd.on?.('plotly_click', (e: PlotHoverEvent) => {
        const p = info(e);
        if (p) clickRef.current?.(p);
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
    <div style={{ position: 'relative', ...(height === 'fill' ? { height: '100%' } : { minHeight: height }) }}>
      <div ref={host} className="plot-host" style={height === 'fill' ? { height: '100%' } : undefined} data-testid={testId} data-ready={ready ? '1' : '0'} />
      {!ready && (
        <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <Loading />
        </div>
      )}
    </div>
  );
});
