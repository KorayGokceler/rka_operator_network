import { useMemo, useState } from 'react';
import { useT } from '../../i18n';
import { useCurrents } from '../../api/hooks';
import { Field, NumInput, Toggle } from '../../components/ui';
import { Menu, Section } from '../../components/Shell';
import { ColormapField } from '../../components/ColormapField';
import type { ScaleMode } from '../../lib/colormap';
import { expandExcitations } from '../../lib/angles';
import { CurrentScene } from './CurrentScene';
import { DownloadResult } from './SummaryCard';
import type { TabProps } from './common';

export function CurrentsTab({ job, geometry, exc, setExc, frame }: TabProps) {
  const i18n = useT();
  const T = i18n.results.currents;
  const [mode, setMode] = useState<ScaleMode>('linear');
  const [range, setRange] = useState(40);
  const cur = useCurrents(job.id, exc);
  const excs = useMemo(() => expandExcitations(job.config.excitation), [job.config]);
  const available = cur.data?.available ?? [0];
  const label = (e: number) => {
    const x = excs[e];
    return x ? `θ ${x.theta_deg}°, φ ${x.phi_deg}° · ${x.polarization === 'theta' ? 'θ' : 'φ'} pol.` : `#${e}`;
  };

  return frame({
    sections: (
      <>
        <Section id="exc" title={T.excitation} value={label(exc)}>
          {available.length <= 400 ? (
            <select aria-label={T.excitation} value={exc} onChange={(e) => setExc(Number(e.target.value))}>
              {available.map((e) => (
                <option key={e} value={e}>
                  {label(e)}
                </option>
              ))}
            </select>
          ) : (
            <Field label={`# (0–${available.length - 1})`}>
              <NumInput aria-label={T.excitation} value={exc} onChange={(v) => setExc(Math.min(excs.length - 1, Math.max(0, Math.round(v))))} />
            </Field>
          )}
          {cur.data && (
            <div className="small faint" style={{ marginTop: 8 }}>
              {T.available}: {available.length}
            </div>
          )}
        </Section>
        <Section id="scale" title={T.colors} value={mode === 'db' ? `dB · ${range}` : T.linear}>
          <div className="fieldset">
            <Field group label={T.scale}>
              <Toggle value={mode} onChange={setMode} options={[{ value: 'linear', label: T.linear }, { value: 'db', label: T.db }]} />
            </Field>
            {mode === 'db' && (
              <Field label={`${T.range}: ${range}`}>
                <input type="range" min={10} max={80} step={5} value={range} onChange={(e) => setRange(Number(e.target.value))} aria-label={T.range} />
              </Field>
            )}
            <ColormapField />
          </div>
        </Section>
      </>
    ),
    tools: (
      <Menu label={i18n.shell.more} icon="more" closeOnClick>
        <DownloadResult job={job} />
      </Menu>
    ),
    stage: <CurrentScene job={job} geometry={geometry} exc={exc} mode={mode} range={range} />,
  });
}
