/**
 * One PNG of the demo view: the 3-D viewers side by side (each with its title), the |J| colour bar, the σ(φ) cut below
 * and a caption line (model, frequency, angle, polarisation, shape parameters). Drawn on a 2-D canvas from the WebGL
 * canvases (rendered with preserveDrawingBuffer) and a Plotly image.
 */
import { colormapCss, type ColormapName } from './colormap';
import { getT } from '../i18n';

export interface SnapshotPanel {
  canvas: HTMLCanvasElement;
  title: string;
}

export interface SnapshotSpec {
  panels: SnapshotPanel[];
  /** panels per row (row-major); default: all in one row */
  columns?: number;
  colorbar?: { colormap: ColormapName; lo: number; hi: number; title: string } | null;
  /** the chart as an image URL (Plotly.toImage); drawn below the panels across the full width */
  chart?: { url: string; title: string } | null;
  caption: string[];
  colors: { bg: string; panel: string; text: string; dim: string };
}

const FONT = "'IBM Plex Sans', system-ui, sans-serif";

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(getT().errors.chartImage));
    img.src = url;
  });
}

function fmt(v: number): string {
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-2 || a >= 1e4)) return v.toExponential(2);
  return Number(v.toPrecision(3)).toString();
}

/** Lines of `text` that fit into `width` (word wrap). */
function wrap(ctx: CanvasRenderingContext2D, text: string, width: number): string[] {
  const out: string[] = [];
  let line = '';
  for (const w of text.split(' ')) {
    const t = line ? `${line} ${w}` : w;
    if (line && ctx.measureText(t).width > width) {
      out.push(line);
      line = w;
    } else line = t;
  }
  if (line) out.push(line);
  return out;
}

/** Grid of the panels: `columns` per row (row-major), column widths / row heights of the largest canvas. */
function grid(panels: SnapshotPanel[], columns: number, gap: number) {
  const cols = Math.max(1, Math.min(columns, panels.length));
  const rows = Math.ceil(panels.length / cols);
  const colW = Array.from({ length: cols }, (_, c) => Math.max(0, ...panels.filter((_, i) => i % cols === c).map((p) => p.canvas.width)));
  const rowH = Array.from({ length: rows }, (_, r) => Math.max(0, ...panels.slice(r * cols, (r + 1) * cols).map((p) => p.canvas.height)));
  const width = colW.reduce((a, b) => a + b, 0) + gap * (cols - 1);
  return { cols, rows, colW, rowH, width };
}

/** Chart width / height in CSS pixels for Plotly.toImage, matching the composed image's width. */
export function chartSize(panels: SnapshotPanel[], columns: number, scale: number): { width: number; height: number } {
  const w = grid(panels, columns, 12 * scale).width / scale;
  return { width: Math.round(w), height: Math.round(Math.min(560, Math.max(320, w * 0.36))) };
}

export async function composeSnapshot(spec: SnapshotSpec, scale: number): Promise<Blob> {
  const s = scale;
  const pad = Math.round(16 * s);
  const gap = Math.round(12 * s);
  const titleH = Math.round(30 * s);
  const g = grid(spec.panels, spec.columns ?? spec.panels.length, gap);
  const panelsW = g.width;
  const ph = g.rowH.reduce((a, b) => a + b, 0) + (titleH + gap) * g.rows - gap - titleH;   // rows below the first title
  const W = panelsW + 2 * pad;
  const chart = spec.chart ? await loadImage(spec.chart.url) : null;
  const chartW = panelsW;
  const chartH = chart ? Math.round((chart.height / chart.width) * chartW) : 0;

  const probe = document.createElement('canvas').getContext('2d');
  if (!probe) throw new Error(getT().errors.canvas2d);
  probe.font = `${Math.round(13 * s)}px ${FONT}`;
  const capLines = spec.caption.flatMap((c) => wrap(probe, c, panelsW));
  const lineH = Math.round(19 * s);
  const capH = capLines.length * lineH;

  const H = pad + titleH + ph + (chart ? gap + titleH + chartH : 0) + (capH ? gap + capH : 0) + pad;
  const cv = document.createElement('canvas');
  cv.width = W;
  cv.height = H;
  const ctx = cv.getContext('2d');
  if (!ctx) throw new Error(getT().errors.canvas2d);
  ctx.fillStyle = spec.colors.bg;
  ctx.fillRect(0, 0, W, H);
  ctx.textBaseline = 'middle';

  const y0 = pad;
  let py = y0;
  for (let r = 0; r < g.rows; r++) {
    let x = pad;
    for (let c = 0; c < g.cols; c++) {
      const p = spec.panels[r * g.cols + c];
      if (p) {
        ctx.fillStyle = spec.colors.panel;
        ctx.fillRect(x, py, g.colW[c], titleH);
        ctx.fillStyle = spec.colors.text;
        ctx.font = `600 ${Math.round(14 * s)}px ${FONT}`;
        ctx.fillText(p.title, x + Math.round(10 * s), py + titleH / 2, g.colW[c] - Math.round(20 * s));
        ctx.drawImage(p.canvas, x, py + titleH);
      }
      x += g.colW[c] + gap;
    }
    py += titleH + g.rowH[r] + gap;
  }

  const cb = spec.colorbar;
  if (cb) {   // bottom-left of the first panel
    const h0 = g.rowH[0];
    const bw = Math.round(16 * s);
    const bh = Math.round(Math.min(170 * s, h0 * 0.45));
    const bx = pad + Math.round(14 * s);
    const by = y0 + titleH + h0 - bh - Math.round(18 * s);
    ctx.fillStyle = spec.colors.bg;
    ctx.fillRect(bx - Math.round(8 * s), by - Math.round(30 * s), Math.round(92 * s), bh + Math.round(42 * s));
    ctx.fillStyle = spec.colors.text;
    ctx.font = `${Math.round(12 * s)}px ${FONT}`;
    ctx.fillText(cb.title, bx, by - Math.round(15 * s));
    for (let i = 0; i < bh; i++) {
      ctx.fillStyle = colormapCss(cb.colormap, 1 - i / Math.max(1, bh - 1));
      ctx.fillRect(bx, by + i, bw, 1);
    }
    ctx.fillStyle = spec.colors.text;
    ctx.font = `${Math.round(11 * s)}px ${FONT}`;
    const tx = bx + bw + Math.round(6 * s);
    ctx.fillText(fmt(cb.hi), tx, by + Math.round(5 * s));
    ctx.fillText(fmt((cb.lo + cb.hi) / 2), tx, by + bh / 2);
    ctx.fillText(fmt(cb.lo), tx, by + bh - Math.round(5 * s));
  }

  let y = y0 + titleH + ph;
  if (chart && spec.chart) {
    y += gap;
    ctx.fillStyle = spec.colors.panel;
    ctx.fillRect(pad, y, chartW, titleH);
    ctx.fillStyle = spec.colors.text;
    ctx.font = `600 ${Math.round(14 * s)}px ${FONT}`;
    ctx.fillText(spec.chart.title, pad + Math.round(10 * s), y + titleH / 2);
    y += titleH;
    ctx.drawImage(chart, pad, y, chartW, chartH);
    y += chartH;
  }
  if (capLines.length) {
    y += gap;
    ctx.fillStyle = spec.colors.dim;
    ctx.font = `${Math.round(13 * s)}px ${FONT}`;
    capLines.forEach((l, i) => ctx.fillText(l, pad, y + i * lineH + lineH / 2));
  }
  return new Promise((resolve, reject) =>
    cv.toBlob((b) => (b ? resolve(b) : reject(new Error(getT().errors.pngEncode))), 'image/png'),
  );
}

/** A file name stem: letters, digits, - _ . only. */
export function fileStem(parts: (string | number | null | undefined)[]): string {
  return parts
    .filter((p) => p != null && p !== '')
    .map((p) => String(p).replace(/[^\p{L}\p{N}._=-]+/gu, '_'))
    .join('_')
    .slice(0, 120);
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
