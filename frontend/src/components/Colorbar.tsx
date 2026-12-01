import { colormapGradientCss, type ColormapName } from '../lib/colormap';
import { formatNumber } from '../lib/format';

export function Colorbar(props: {
  colormap: ColormapName;
  lo: number;
  hi: number;
  title: string;
  unit?: string;
  height?: number;
  digits?: number;
}) {
  const { lo, hi } = props;
  const mid = (lo + hi) / 2;
  const f = (v: number) => formatNumber(v, props.digits ?? 3);
  return (
    <div className="overlay-card" data-testid="colorbar">
      <div className="small muted" style={{ marginBottom: 6, whiteSpace: 'nowrap' }}>
        {props.title}
      </div>
      <div className="colorbar" style={{ height: props.height ?? 190 }}>
        <div className="bar" style={{ background: colormapGradientCss(props.colormap, 'to top') }} />
        <div className="ticks mono">
          <span>{f(hi)}</span>
          <span>{f(mid)}</span>
          <span>{f(lo)}</span>
        </div>
      </div>
    </div>
  );
}
