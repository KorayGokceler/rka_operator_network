import { useMemo, useState } from 'react';
import { useT } from '../i18n';
import type { Geometry } from '../api/types';
import { useMesh } from '../api/hooks';
import { Scene3D } from '../three/Scene3D';
import { BoundsBox, EDGE_LIMIT, SolidMesh, WorldAxes } from '../three/MeshObjects';
import { boundsFrom, computeBounds } from '../three/meshUtils';
import { Menu, StageTitle } from './Shell';
import { Check, Loading } from './ui';
import { formatInt, formatLength } from '../lib/format';

/** The body on the stage; everything about how it is drawn sits in the view menu. */
export function GeometryViewer({ geometry }: { geometry: Geometry }) {
  const i18n = useT();
  const v = i18n.geometry.viewer;
  const mesh = useMesh(geometry.id);
  const [wire, setWire] = useState(false);
  const [edges, setEdges] = useState(false);
  const [bbox, setBbox] = useState(false);
  const [axes, setAxes] = useState(false);
  const [reset, setReset] = useState(0);

  const bounds = useMemo(() => {
    if (mesh.data) return computeBounds(mesh.data.vertices);
    return boundsFrom(geometry.bbox_min, geometry.bbox_max);
  }, [mesh.data, geometry.bbox_min, geometry.bbox_max]);

  const tooBigForEdges = geometry.n_triangles > EDGE_LIMIT;

  return (
    <Scene3D
      bounds={bounds}
      resetToken={reset}
      quality={geometry.n_triangles > 500_000 ? 'low' : 'high'}
      overlay={
        <>
          <StageTitle title={geometry.name}>
            <span data-testid="dims" title={v.dims}>
              {formatLength(bounds.size[0])} × {formatLength(bounds.size[1])} × {formatLength(bounds.size[2])}
            </span>
            {' · '}
            {formatInt(geometry.n_triangles)} {i18n.geometry.triangles}
          </StageTitle>
          <div className="stage-tools">
            <Menu label={i18n.shell.view} icon="view" testId="view-menu">
              <Check checked={wire} onChange={setWire}>
                {v.wireframe}
              </Check>
              <span title={tooBigForEdges ? v.edgesDisabled : undefined}>
                <Check checked={edges && !tooBigForEdges} onChange={setEdges} disabled={tooBigForEdges}>
                  {v.edges}
                </Check>
              </span>
              <Check checked={bbox} onChange={setBbox}>
                {v.bbox}
              </Check>
              <Check checked={axes} onChange={setAxes}>
                {v.axes}
              </Check>
              <hr />
              <button type="button" className="menu-item" onClick={() => setReset((n) => n + 1)}>
                {v.reset}
              </button>
            </Menu>
          </div>
          {mesh.isLoading && (
            <div className="stage-center">
              <Loading text={v.loadingMesh} />
            </div>
          )}
        </>
      }
    >
      {mesh.data && <SolidMesh mesh={mesh.data} wireframe={wire} edges={edges} />}
      {bbox && <BoundsBox bounds={bounds} />}
      {axes && <WorldAxes size={bounds.radius * 1.4} />}
    </Scene3D>
  );
}
