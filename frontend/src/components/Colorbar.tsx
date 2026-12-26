import { colormapGradientCss, type ColormapName } from '../lib/colormap';
import { formatNumber } from '../lib/format';

/** Colour scale in the lower left corner of a scene. */
export function Colorbar(props: { colormap: ColormapName; lo: number; hi: number; title: string; digits?: number }) {
  const { lo, hi } = props;
  const f = (v: number) => formatNumber(v, props.digits ?? 3);
  return (
    <div className="colorbar" data-testid="colorbar">
      <div>{props.title}</div>
      <div className="bar" style={{ background: colormapGradientCss(props.colormap, 'to right') }} />
      <div className="ticks">
        <span>{f(lo)}</span>
        <span>{f((lo + hi) / 2)}</span>
        <span>{f(hi)}</span>
      </div>
    </div>
  );
}
