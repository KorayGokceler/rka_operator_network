import { useMemo, useState } from 'react';
import { useT } from '../../i18n';
import { useCurrents, useMesh } from '../../api/hooks';
import { Field, Loading, NumInput, Panel, Toggle } from '../../components/ui';
import { Colorbar } from '../../components/Colorbar';
import { Scene3D } from '../../three/Scene3D';
import { ColoredMesh } from '../../three/MeshObjects';
import { boundsFrom, computeBounds } from '../../three/meshUtils';
import { colorizeToBytes, normalizeValues, type ColormapName, type ScaleMode } from '../../lib/colormap';
import { expandExcitations } from '../../lib/angles';
import { polPairLabel } from '../../lib/rcs';
import type { TabProps } from './common';

export function CurrentsTab({ job, geometry }: TabProps) {
  const i18n = useT();
  const [exc, setExc] = useState(0);
  const [cmap, setCmap] = useState<ColormapName>('jet');
  const [mode, setMode] = useState<ScaleMode>('linear');
  const [range, setRange] = useState(40);
  const cur = useCurrents(job.id, exc);
  const mesh = useMesh(job.geometry_id);
  const excs = useMemo(() => expandExcitations(job.config.excitation), [job.config]);

  const bounds = useMemo(
    () => (mesh.data ? computeBounds(mesh.data.vertices) : geometry ? boundsFrom(geometry.bbox_min, geometry.bbox_max) : boundsFrom([-1, -1, -1], [1, 1, 1])),
    [mesh.data, geometry],
  );

  const norm = useMemo(() => {
    if (!cur.data) return null;
    return normalizeValues(cur.data.magnitude, mode, cur.data.min, cur.data.max, range);
  }, [cur.data, mode, range]);
  const colors = useMemo(() => (norm ? colorizeToBytes(norm.norm, cmap) : null), [norm, cmap]);

  const available = cur.data?.available ?? [0];
  const label = (e: number) => {
    const x = excs[e];
    return x ? `#${e} — θ=${x.theta_deg}°, φ=${x.phi_deg}°, ${polPairLabel(x.polarization, x.polarization)}` : `#${e}`;
  };
  const noData = cur.isError;
  const tooFew = mesh.data && cur.data && cur.data.magnitude.length !== mesh.data.triangles.length / 3;

  return (
    <div className="grid-results" style={{ gridTemplateColumns: '280px minmax(0, 1fr)' }}>
      <Panel title={i18n.results.tabs.currents}>
        <div className="stack" style={{ gap: 14 }}>
          <Field label={i18n.results.currents.excitation}>
            {available.length <= 400 ? (
              <select aria-label={i18n.results.currents.excitation} value={exc} onChange={(e) => setExc(Number(e.target.value))}>
                {available.map((e) => (
                  <option key={e} value={e}>
                    {label(e)}
                  </option>
                ))}
              </select>
            ) : (
              <NumInput aria-label={i18n.results.currents.excitation} value={exc} onChange={(v) => setExc(Math.max(0, Math.round(v)))} />
            )}
          </Field>
          <Field group label={i18n.results.currents.colormap}>
            <Toggle value={cmap} onChange={setCmap} options={[{ value: 'jet', label: 'Jet' }, { value: 'viridis', label: 'Viridis' }]} />
          </Field>
          <Field group label={i18n.results.currents.scale}>
            <Toggle value={mode} onChange={setMode} options={[{ value: 'linear', label: i18n.results.currents.linear }, { value: 'db', label: i18n.results.currents.db }]} />
          </Field>
          {mode === 'db' && (
            <Field label={`${i18n.results.currents.range}: ${range}`}>
              <input type="range" min={10} max={80} step={5} value={range} onChange={(e) => setRange(Number(e.target.value))} aria-label={i18n.results.currents.range} />
            </Field>
          )}
          {cur.data && (
            <dl className="kv small">
              <dt>{i18n.results.currents.min}</dt>
              <dd className="mono">{cur.data.min.toExponential(3)} A/m</dd>
              <dt>{i18n.results.currents.max}</dt>
              <dd className="mono">{cur.data.max.toExponential(3)} A/m</dd>
              <dt>{i18n.results.currents.available}</dt>
              <dd className="mono">{cur.data.available.length}</dd>
            </dl>
          )}
        </div>
      </Panel>
      <div className="stack">
        {noData ? (
          <Panel>
            <div className="empty">{i18n.results.currents.none}</div>
          </Panel>
        ) : (
          <Scene3D
            bounds={bounds}
            height={600}
            overlay={
              <>
                {(cur.isLoading || mesh.isLoading) && (
                  <div className="overlay-tl" style={{ top: '45%', left: '40%' }}>
                    <Loading text={i18n.results.currents.loading} />
                  </div>
                )}
                {norm && (
                  <div className="overlay-bl">
                    <Colorbar
                      colormap={cmap}
                      lo={mode === 'db' ? norm.scale.lo : cur.data!.min}
                      hi={mode === 'db' ? 0 : cur.data!.max}
                      title={mode === 'db' ? i18n.results.currents.legendDb : i18n.results.currents.legend}
                    />
                  </div>
                )}
              </>
            }
          >
            {mesh.data && !tooFew && <ColoredMesh mesh={mesh.data} colors={colors} />}
          </Scene3D>
        )}
      </div>
    </div>
  );
}
