/** What the pages of both kinds of design family share: small helpers, the view menu of the stage and the PNG export. */
import { useEffect, useState, type RefObject } from 'react';
import { bt, getLocale, getT, useT } from '../../i18n';
import { ApiError } from '../../api/client';
import { savePng } from '../../api/exports';
import { loadPlotly, PLOT_COLORS } from '../../charts/PlotlyChart';
import { ColormapField } from '../../components/ColormapField';
import { Menu } from '../../components/Shell';
import { Field, Spinner, Toggle } from '../../components/ui';
import { BRAND } from '../../lib/brand';
import type { ColormapName } from '../../lib/colormap';
import { chartSize, composeSnapshot, downloadBlob, fileStem, type SnapshotPanel } from '../../lib/snapshot';
import type { Theme } from '../../store/ui';
import { SCENE } from '../../three/palette';
import type { ViewPreset } from '../../three/Scene3D';

export function useDebounced<V>(value: V, ms: number): V {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export const ms = (x: number | undefined) => (x == null ? '–' : x < 10 ? x.toFixed(1) : Math.round(x).toString());

export function percentile(values: Float32Array, q: number): number {
  const s = Float32Array.from(values).sort();
  const v = s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
  return v > 0 ? v : s[s.length - 1] || 1;
}

export function errorText(e: unknown): string | null {
  if (!e) return null;
  if (e instanceof ApiError && e.status === 499) return null;
  return bt(e instanceof Error ? e.message : String(e));
}

export type StageLayout = 'single' | 'three';

/** One 3-D view, or top / bottom / side in a row. */
export function useViews(layout: StageLayout): { v: ViewPreset; label: string }[] {
  const T = useT().demo;
  return layout === 'three'
    ? [
        { v: 'top', label: T.viewTop },
        { v: 'bottom', label: T.viewBottom },
        { v: 'side', label: T.viewSide },
      ]
    : [{ v: 'iso', label: '' }];
}

export const withView = (title: string, label: string) => (label ? `${label} · ${title}` : title);

/** Colour scale and layout of the stage, as set in its view menu. */
export interface StageView {
  layout: StageLayout;
  db: boolean;
  range: number;
  scaleMode: 'auto' | 'fixed';
  fixedMax: number | null;
}

export const STAGE_VIEW: StageView = { layout: 'single', db: false, range: 40, scaleMode: 'auto', fixedMax: null };

export interface ExportState {
  busy: boolean;
  msg: string | null;
  err: boolean;
}

/** View menu and export menu at the top right of the stage. */
export function StageTools(props: {
  view: StageView;
  onView: (v: StageView) => void;
  autoMax: number | null;
  exportState: ExportState;
  onExport: (where: 'drive' | 'download') => void;
}) {
  const i18n = useT();
  const T = i18n.demo;
  const { view, onView, exportState } = props;
  return (
    <div className="stage-tools">
      {exportState.busy && <Spinner />}
      <Menu label={i18n.shell.view} icon="view" testId="demo-view-menu">
        <Field group label={T.layout}>
          <Toggle value={view.layout} onChange={(layout) => onView({ ...view, layout })} options={[{ value: 'single', label: T.layoutSingle }, { value: 'three', label: T.layoutThree }]} />
        </Field>
        <Field group label="|J|">
          <Toggle value={view.db ? 'db' : 'linear'} onChange={(v) => onView({ ...view, db: v === 'db' })} options={[{ value: 'linear', label: T.linear }, { value: 'db', label: T.db }]} />
        </Field>
        {view.db && (
          <Field label={`${T.range}: ${view.range} dB`}>
            <input type="range" min={10} max={60} step={5} value={view.range} onChange={(e) => onView({ ...view, range: Number(e.target.value) })} aria-label={T.range} />
          </Field>
        )}
        <Field group label={T.colorScale}>
          <Toggle
            value={view.scaleMode}
            onChange={(v) => onView({ ...view, scaleMode: v, fixedMax: v === 'fixed' ? props.autoMax : view.fixedMax })}
            options={[{ value: 'auto', label: T.scaleAuto }, { value: 'fixed', label: T.scaleFixed }]}
          />
        </Field>
        <ColormapField />
      </Menu>
      <Menu label={i18n.shell.more} icon="more" closeOnClick>
        <button type="button" className="menu-item" data-testid="demo-export-download" disabled={exportState.busy} onClick={() => props.onExport('download')}>
          {T.exportDownload}
        </button>
        <button type="button" className="menu-item" data-testid="demo-export-drive" disabled={exportState.busy} title={T.exportDriveTitle} onClick={() => props.onExport('drive')}>
          {T.exportDrive}
        </button>
      </Menu>
    </div>
  );
}

export interface StagePng {
  viewers: RefObject<HTMLDivElement>;
  chart: RefObject<HTMLDivElement>;
  columns: number;
  theme: Theme;
  colormap: ColormapName;
  view: StageView;
  /** upper end of the colour scale, null without a coloured body */
  scaleMax: number | null;
  chartTitle: string;
  /** lines under the picture (the time is added) */
  caption: string[];
  /** parts of the file name (the time is added) */
  stem: (string | number | null | undefined)[];
}

/** The viewers as shown + colour bar + σ(φ) cut + caption as one PNG. */
async function stagePng(p: StagePng): Promise<{ blob: Blob; stem: string }> {
  const T = getT().demo;
  const panels: SnapshotPanel[] = [];
  p.viewers.current?.querySelectorAll<HTMLElement>('[data-snap-title]').forEach((el) => {
    const canvas = el.querySelector<HTMLCanvasElement>('.viewport canvas');
    if (canvas) panels.push({ canvas, title: el.dataset.snapTitle ?? '' });
  });
  if (!panels.length) throw new Error(getT().errors.noViewer);
  const canvases = panels.map((x) => x.canvas);
  const scale = canvases[0].width / Math.max(1, canvases[0].clientWidth);
  const c = PLOT_COLORS[p.theme];
  let chart: { url: string; title: string } | null = null;
  const gd = p.chart.current?.querySelector<HTMLElement>('.plot-host');
  if (gd && gd.querySelector('.plotly')) {
    const P = await loadPlotly();
    const sz = chartSize(panels, p.columns, scale);
    chart = { url: await P.toImage(gd, { format: 'png', width: sz.width, height: sz.height, scale }), title: p.chartTitle };
  }
  const { db, range } = p.view;
  const blob = await composeSnapshot(
    {
      panels,
      columns: p.columns,
      colorbar: p.scaleMax ? { colormap: p.colormap, lo: db ? -range : 0, hi: db ? 0 : p.scaleMax, title: db ? T.legendDb : T.legend } : null,
      chart,
      caption: [...p.caption, `${BRAND.company} · ${new Date().toLocaleString(getLocale())}`],
      colors: { bg: SCENE[p.theme].bg, panel: c.paper, text: c.text, dim: c.dim },
    },
    scale,
  );
  const now = new Date();
  const two = (x: number) => String(x).padStart(2, '0');
  const stamp = `${now.getFullYear()}${two(now.getMonth() + 1)}${two(now.getDate())}-${two(now.getHours())}${two(now.getMinutes())}${two(now.getSeconds())}`;
  return { blob, stem: fileStem([...p.stem, stamp]) };
}

/** PNG of the stage to the export folder of the server (Drive) or as a download. */
export function useStageExport(): [ExportState, (where: 'drive' | 'download', png: StagePng) => Promise<void>] {
  const [state, setState] = useState<ExportState>({ busy: false, msg: null, err: false });
  const run = async (where: 'drive' | 'download', png: StagePng) => {
    const T = getT().demo;
    setState({ busy: true, msg: T.exporting, err: false });
    try {
      const { blob, stem } = await stagePng(png);
      if (where === 'download') {
        downloadBlob(blob, `${stem}.png`);
        setState({ busy: false, msg: null, err: false });
      } else {
        const r = await savePng(blob, stem);
        setState({ busy: false, msg: T.exported(r.path), err: false });
      }
    } catch (e) {
      setState({ busy: false, msg: `${T.exportError}: ${errorText(e)}`, err: true });
    }
  };
  return [state, run];
}
