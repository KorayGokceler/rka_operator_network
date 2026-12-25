import { useMemo, useState } from 'react';
import { useQueries } from '@tanstack/react-query';
import { useT } from '../../i18n';
import { rcsQueryOptions, useMesh } from '../../api/hooks';
import type { Polarization } from '../../api/types';
import { Check, Field, Loading, Panel } from '../../components/ui';
import { Colorbar } from '../../components/Colorbar';
import { Scene3D } from '../../three/Scene3D';
import { SolidMesh } from '../../three/MeshObjects';
import { RcsLobe, type LobeGrid } from '../../three/RcsLobe';
import { boundsFrom, computeBounds } from '../../three/meshUtils';
import type { ColormapName } from '../../lib/colormap';
import { expandAngleSpec } from '../../lib/angles';
import { COMBOS, comboKey, patternGridFromResponses, sweepKind, uniqueSorted } from '../../lib/rcsSeries';
import { polPairLabel } from '../../lib/rcs';
import { formatNumber } from '../../lib/format';
import type { TabProps } from './common';

export function PatternTab({ job, geometry }: TabProps) {
  const i18n = useT();
  const cfg = job.config;
  const mono = cfg.excitation.mode === 'monostatic';
  const txPols = cfg.excitation.polarizations;
  const [pol, setPol] = useState<string>(comboKey(txPols[0] ?? 'theta', txPols[0] ?? 'theta'));
  const [rangeDb, setRangeDb] = useState(40);
  const [scale, setScale] = useState(1.2);
  const [showMesh, setShowMesh] = useState(true);
  const [cmap] = useState<ColormapName>('jet');
  const mesh = useMesh(job.geometry_id);

  const phis = useMemo(() => uniqueSorted(expandAngleSpec(cfg.excitation.phi_deg)), [cfg]);
  const thetas = useMemo(() => expandAngleSpec(cfg.excitation.theta_deg), [cfg]);
  const [rx, tx] = pol.split('_') as [Polarization, Polarization];

  // θ sweep / grid: one φ-cut query per φ; φ sweep at a single θ: one θ-cut query returns the whole ring
  const uniqThetas = useMemo(() => uniqueSorted(thetas), [thetas]);
  const phiSweep = sweepKind(uniqThetas, phis) === 'phi';
  const queries = useQueries({
    queries: !mono
      ? []
      : phiSweep
        ? [rcsQueryOptions(job.id, { tx, rx, excitation_theta_deg: uniqThetas[0] })]
        : phis.slice(0, 120).map((p) => rcsQueryOptions(job.id, { tx, rx, excitation_phi_deg: p })),
  });
  const loading = queries.some((q) => q.isLoading);

  const grid: LobeGrid | null = useMemo(() => {
    if (!mono || queries.length === 0 || queries.some((q) => !q.data)) return null;
    return patternGridFromResponses(queries.map((q) => q.data!));
  }, [mono, queries]);

  const maxDb = useMemo(() => (grid ? Math.max(...grid.db.flat().filter((v) => v > -399)) : 0), [grid]);
  const floorDb = maxDb - rangeDb;

  const bounds = useMemo(
    () => (mesh.data ? computeBounds(mesh.data.vertices) : geometry ? boundsFrom(geometry.bbox_min, geometry.bbox_max) : boundsFrom([-1, -1, -1], [1, 1, 1])),
    [mesh.data, geometry],
  );
  const lobeScale = bounds.radius * scale * 1.3;
  const fit = useMemo(() => ({ ...bounds, radius: Math.max(bounds.radius, lobeScale) * 1.05 }), [bounds, lobeScale]);

  if (!mono) {
    return (
      <Panel>
        <div className="empty">{i18n.results.pattern.monoOnly}</div>
      </Panel>
    );
  }

  return (
    <div className="grid-results" style={{ gridTemplateColumns: '280px minmax(0, 1fr)' }}>
      <Panel title={i18n.results.tabs.pattern}>
        <div className="stack" style={{ gap: 14 }}>
          <Field group label={i18n.results.pattern.pol}>
            <div className="chips">
              {COMBOS.map((c) => {
                const k = comboKey(c.rx, c.tx);
                return (
                  <button key={k} className={`chip ${pol === k ? 'on' : ''}`} disabled={!txPols.includes(c.tx)} onClick={() => setPol(k)} aria-pressed={pol === k}>
                    σ {polPairLabel(c.rx, c.tx)}
                  </button>
                );
              })}
            </div>
          </Field>
          <Field label={`${i18n.results.pattern.floor}: ${formatNumber(floorDb, 4)} (${rangeDb} dB)`}>
            <input type="range" min={10} max={80} step={5} value={rangeDb} onChange={(e) => setRangeDb(Number(e.target.value))} aria-label={i18n.results.pattern.floor} />
          </Field>
          <Field label={`${i18n.results.pattern.scale}: ${scale.toFixed(1)}×`}>
            <input type="range" min={0.4} max={3} step={0.1} value={scale} onChange={(e) => setScale(Number(e.target.value))} aria-label={i18n.results.pattern.scale} />
          </Field>
          <Check checked={showMesh} onChange={setShowMesh}>
            {i18n.results.pattern.showMesh}
          </Check>
          <dl className="kv small">
            <dt>{i18n.results.pattern.max}</dt>
            <dd className="mono">{grid ? `${maxDb.toFixed(1)} dBsm` : '—'}</dd>
            <dt>{i18n.results.pattern.phiCut}</dt>
            <dd className="mono">{phis.length} ({phis.length > 1 ? i18n.results.pattern.surface : i18n.results.pattern.cut})</dd>
            <dt>θ</dt>
            <dd className="mono">{thetas.length}</dd>
          </dl>
        </div>
      </Panel>
      <Scene3D
        bounds={fit}
        height={600}
        overlay={
          <>
            {(loading || mesh.isLoading) && (
              <div className="overlay-tl" style={{ top: '45%', left: '40%' }}>
                <Loading text={i18n.results.pattern.loading} />
              </div>
            )}
            {grid && (
              <div className="overlay-bl">
                <Colorbar colormap={cmap} lo={floorDb} hi={maxDb} title={i18n.results.pattern.colorbar} digits={3} />
              </div>
            )}
          </>
        }
      >
        {mesh.data && showMesh && <SolidMesh mesh={mesh.data} color="#9aa6b8" opacity={0.9} />}
        {grid && <RcsLobe grid={grid} floorDb={floorDb} maxDb={maxDb} radiusScale={lobeScale} center={bounds.center} colormap={cmap} />}
      </Scene3D>
    </div>
  );
}
