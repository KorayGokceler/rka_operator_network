import { useMemo, useState } from 'react';
import { useQueries } from '@tanstack/react-query';
import { useT } from '../../i18n';
import { rcsQueryOptions, useMesh } from '../../api/hooks';
import type { Polarization } from '../../api/types';
import { Check, Field, Loading } from '../../components/ui';
import { Menu, Section } from '../../components/Shell';
import { usePrefs } from '../../store/ui';
import { Colorbar } from '../../components/Colorbar';
import { Scene3D } from '../../three/Scene3D';
import { SolidMesh } from '../../three/MeshObjects';
import { RcsLobe, type LobeGrid } from '../../three/RcsLobe';
import { boundsFrom, computeBounds } from '../../three/meshUtils';
import { expandAngleSpec } from '../../lib/angles';
import { COMBOS, comboKey, patternGridFromResponses, sweepKind, uniqueSorted } from '../../lib/rcsSeries';
import { polPairLabel } from '../../lib/rcs';
import { formatNumber } from '../../lib/format';
import { DownloadResult } from './SummaryCard';
import type { TabProps } from './common';

export function PatternTab({ job, geometry, frame }: TabProps) {
  const i18n = useT();
  const cfg = job.config;
  const mono = cfg.excitation.mode === 'monostatic';
  const txPols = cfg.excitation.polarizations;
  const [pol, setPol] = useState<string>(comboKey(txPols[0] ?? 'theta', txPols[0] ?? 'theta'));
  const [rangeDb, setRangeDb] = useState(40);
  const [scale, setScale] = useState(1.2);
  const [showMesh, setShowMesh] = useState(true);
  const cmap = usePrefs((s) => s.colormap);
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

  const P = i18n.results.pattern;
  if (!mono) return frame({ stage: <div className="stage-center"><div className="empty">{P.monoOnly}</div></div> });

  return frame({
    sections: (
      <>
        <Section id="pol" title={P.pol} value={`σ ${polPairLabel(rx, tx)}`}>
          <div className="chips">
            {COMBOS.map((c) => {
              const k = comboKey(c.rx, c.tx);
              return (
                <button type="button" key={k} className={`chip ${pol === k ? 'on' : ''}`} disabled={!txPols.includes(c.tx)} onClick={() => setPol(k)} aria-pressed={pol === k}>
                  σ {polPairLabel(c.rx, c.tx)}
                </button>
              );
            })}
          </div>
        </Section>
        <Section id="shape" title={P.scale} value={`${rangeDb} dB · ${scale.toFixed(1)}×`}>
          <div className="fieldset">
            <Field label={`${P.floor}: ${formatNumber(floorDb, 4)} (${rangeDb} dB)`}>
              <input type="range" min={10} max={80} step={5} value={rangeDb} onChange={(e) => setRangeDb(Number(e.target.value))} aria-label={P.floor} />
            </Field>
            <Field label={`${P.scale}: ${scale.toFixed(1)}×`}>
              <input type="range" min={0.4} max={3} step={0.1} value={scale} onChange={(e) => setScale(Number(e.target.value))} aria-label={P.scale} />
            </Field>
            <Check checked={showMesh} onChange={setShowMesh}>
              {P.showMesh}
            </Check>
          </div>
        </Section>
      </>
    ),
    tools: (
      <Menu label={i18n.shell.more} icon="more" closeOnClick>
        <DownloadResult job={job} />
      </Menu>
    ),
    stage: (
      <Scene3D
        bounds={fit}
        overlay={
          <>
            {grid && (
              <div className="stage-title">
                <div className="s">
                  {P.max}: {maxDb.toFixed(1)} dBsm
                </div>
              </div>
            )}
            {(loading || mesh.isLoading) && (
              <div className="stage-center">
                <Loading text={P.loading} />
              </div>
            )}
            {grid && <Colorbar colormap={cmap} lo={floorDb} hi={maxDb} title={P.colorbar} digits={3} />}
          </>
        }
      >
        {mesh.data && showMesh && <SolidMesh mesh={mesh.data} opacity={0.9} />}
        {grid && <RcsLobe grid={grid} floorDb={floorDb} maxDb={maxDb} radiusScale={lobeScale} center={bounds.center} colormap={cmap} />}
      </Scene3D>
    ),
  });
}
