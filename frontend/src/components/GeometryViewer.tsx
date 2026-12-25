import { useMemo, useState } from 'react';
import { useT } from '../i18n';
import type { Geometry } from '../api/types';
import { useMesh } from '../api/hooks';
import { Scene3D } from '../three/Scene3D';
import { BoundsBox, EDGE_LIMIT, SolidMesh, WorldAxes } from '../three/MeshObjects';
import { boundsFrom, computeBounds } from '../three/meshUtils';
import { Check, Loading } from './ui';
import { formatLength } from '../lib/format';

export function GeometryViewer({ geometry, height = 560 }: { geometry: Geometry; height?: number }) {
  const i18n = useT();
  const mesh = useMesh(geometry.id);
  const [wire, setWire] = useState(false);
  const [edges, setEdges] = useState(false);
  const [bbox, setBbox] = useState(true);
  const [axes, setAxes] = useState(true);
  const [reset, setReset] = useState(0);

  const bounds = useMemo(() => {
    if (mesh.data) return computeBounds(mesh.data.vertices);
    return boundsFrom(geometry.bbox_min, geometry.bbox_max);
  }, [mesh.data, geometry.bbox_min, geometry.bbox_max]);

  const tooBigForEdges = geometry.n_triangles > EDGE_LIMIT;

  return (
    <div className="panel" style={{ overflow: 'hidden' }}>
      <div className="toolbar">
        <Check checked={wire} onChange={setWire}>
          {i18n.geometry.viewer.wireframe}
        </Check>
        <span style={{ display: 'inline-flex' }} title={tooBigForEdges ? i18n.geometry.viewer.edgesDisabled : undefined}>
          <Check checked={edges && !tooBigForEdges} onChange={setEdges} disabled={tooBigForEdges}>
            {i18n.geometry.viewer.edges}
          </Check>
        </span>
        <Check checked={bbox} onChange={setBbox}>
          {i18n.geometry.viewer.bbox}
        </Check>
        <Check checked={axes} onChange={setAxes}>
          {i18n.geometry.viewer.axes}
        </Check>
        <span className="spacer" />
        <button className="btn sm" onClick={() => setReset((n) => n + 1)}>
          {i18n.geometry.viewer.reset}
        </button>
      </div>
      <Scene3D
        bounds={bounds}
        resetToken={reset}
        height={height}
        quality={geometry.n_triangles > 500_000 ? 'low' : 'high'}
        overlay={
          <>
            <div className="overlay-tl">
              <div className="overlay-card mono" data-testid="dims">
                {i18n.geometry.viewer.dims}: {formatLength(bounds.size[0])} × {formatLength(bounds.size[1])} ×{' '}
                {formatLength(bounds.size[2])}
              </div>
            </div>
            {mesh.isLoading && (
              <div className="overlay-tl" style={{ top: '45%', left: '40%' }}>
                <Loading text={i18n.geometry.viewer.loadingMesh} />
              </div>
            )}
          </>
        }
      >
        {mesh.data && <SolidMesh mesh={mesh.data} wireframe={wire} edges={edges} />}
        {bbox && <BoundsBox bounds={bounds} />}
        {axes && <WorldAxes size={bounds.radius * 1.4} />}
      </Scene3D>
    </div>
  );
}
