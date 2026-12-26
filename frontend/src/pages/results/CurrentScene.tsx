import { useMemo, type ReactNode } from 'react';
import { useT } from '../../i18n';
import { useCurrents, useMesh } from '../../api/hooks';
import { Loading } from '../../components/ui';
import { Colorbar } from '../../components/Colorbar';
import { StageTitle } from '../../components/Shell';
import { Scene3D } from '../../three/Scene3D';
import { ColoredMesh } from '../../three/MeshObjects';
import { boundsFrom, computeBounds } from '../../three/meshUtils';
import { colorizeToBytes, normalizeValues, type ScaleMode } from '../../lib/colormap';
import { expandExcitations } from '../../lib/angles';
import { usePrefs } from '../../store/ui';
import { IncidenceArrow } from '../demo/DemoScene';
import type { Geometry, Job } from '../../api/types';

/** Surface current of one excitation on the body, with the direction the wave comes from. */
export function CurrentScene(props: { job: Job; geometry: Geometry | undefined; exc: number; mode?: ScaleMode; range?: number; tools?: ReactNode }) {
  const T = useT().results.currents;
  const { job, geometry, exc } = props;
  const mode = props.mode ?? 'linear';
  const range = props.range ?? 40;
  const cmap = usePrefs((s) => s.colormap);
  const cur = useCurrents(job.id, exc);
  const mesh = useMesh(job.geometry_id);
  const x = useMemo(() => expandExcitations(job.config.excitation)[exc], [job.config, exc]);

  const bounds = useMemo(
    () => (mesh.data ? computeBounds(mesh.data.vertices) : geometry ? boundsFrom(geometry.bbox_min, geometry.bbox_max) : boundsFrom([-1, -1, -1], [1, 1, 1])),
    [mesh.data, geometry],
  );
  const norm = useMemo(() => (cur.data ? normalizeValues(cur.data.magnitude, mode, cur.data.min, cur.data.max, range) : null), [cur.data, mode, range]);
  const colors = useMemo(() => (norm ? colorizeToBytes(norm.norm, cmap) : null), [norm, cmap]);
  const mismatch = mesh.data && cur.data && cur.data.magnitude.length !== mesh.data.triangles.length / 3;

  if (cur.isError) {
    return (
      <div className="stage-center">
        <div className="empty">{T.none}</div>
      </div>
    );
  }
  return (
    <Scene3D
      bounds={bounds}
      overlay={
        <>
          <StageTitle title={T.title}>{x && `θ ${x.theta_deg}°, φ ${x.phi_deg}° · ${x.polarization === 'theta' ? 'θ' : 'φ'} pol.`}</StageTitle>
          {props.tools && <div className="stage-tools">{props.tools}</div>}
          {(cur.isLoading || mesh.isLoading) && (
            <div className="stage-center">
              <Loading text={T.loading} />
            </div>
          )}
          {norm && cur.data && (
            <Colorbar
              colormap={cmap}
              lo={mode === 'db' ? norm.scale.lo : cur.data.min}
              hi={mode === 'db' ? 0 : cur.data.max}
              title={mode === 'db' ? T.legendDb : T.legend}
            />
          )}
        </>
      }
    >
      {mesh.data && !mismatch && <ColoredMesh mesh={mesh.data} colors={colors} />}
      {x && <IncidenceArrow bounds={bounds} thetaDeg={x.theta_deg} phiDeg={x.phi_deg} pol={x.polarization} near />}
    </Scene3D>
  );
}
