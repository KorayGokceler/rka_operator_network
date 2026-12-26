import { useT } from '../i18n';
import { COLORMAPS, type ColormapName } from '../lib/colormap';
import { usePrefs } from '../store/ui';
import { Field, Toggle } from './ui';

const NAMES: Record<ColormapName, string> = { inferno: 'Inferno', viridis: 'Viridis', jet: 'Jet' };

/** Colour map of the surface current, remembered for all pages. */
export function ColormapField() {
  const T = useT().results.currents;
  const value = usePrefs((s) => s.colormap);
  const set = usePrefs((s) => s.setColormap);
  return (
    <Field group label={T.colormap}>
      <Toggle value={value} onChange={set} options={COLORMAPS.map((c) => ({ value: c, label: NAMES[c] }))} />
    </Field>
  );
}
