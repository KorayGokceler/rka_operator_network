import { useMemo, type ReactNode } from 'react';
import * as THREE from 'three';
import { Html } from '@react-three/drei';
import type { MeshData, Polarization } from '../api/types';
import { Scene3D } from './Scene3D';
import { SolidMesh } from './MeshObjects';
import { Arrow } from './Arrow';
import { boundsFrom, type Bounds } from './meshUtils';
import { type IncidenceAngle, polarizationVector, propagationDir, rHat } from '../lib/angles';
import { useT } from '../i18n';
import { SCENE } from './palette';
import { useUi } from '../store/ui';

function PointCloud({ points, color, size }: { points: Float32Array; color: string; size: number }) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(points, 3));
    return g;
  }, [points]);
  return (
    <points geometry={geo}>
      <pointsMaterial color={color} size={size} sizeAttenuation={false} />
    </points>
  );
}

function dirPoints(angles: IncidenceAngle[], radius: number, center: [number, number, number], max = 800): Float32Array {
  const step = Math.max(1, Math.ceil(angles.length / max));
  const out: number[] = [];
  for (let i = 0; i < angles.length; i += step) {
    const r = rHat(angles[i].theta_deg, angles[i].phi_deg);
    out.push(center[0] + r[0] * radius, center[1] + r[1] * radius, center[2] + r[2] * radius);
  }
  return Float32Array.from(out);
}

export function SetupPreview(props: {
  mesh: MeshData | undefined;
  bounds: Bounds;
  incidence: IncidenceAngle | undefined;
  allIncidences: IncidenceAngle[];
  observations?: IncidenceAngle[];
  polarization: Polarization;
  height?: number | string;
  overlay?: ReactNode;
}) {
  const { bounds, incidence } = props;
  const col = SCENE[useUi((s) => s.theme)];
  const R = bounds.radius;
  const fit = useMemo(() => ({ ...boundsFrom(bounds.min, bounds.max), radius: R * 1.42 }), [bounds, R]);
  const dist = R * 1.5;
  const c = bounds.center;

  const incPts = useMemo(() => dirPoints(props.allIncidences, dist, c), [props.allIncidences, dist, c]);
  const obsPts = useMemo(
    () => (props.observations ? dirPoints(props.observations, R * 1.3, c) : null),
    [props.observations, R, c],
  );

  const arrows = useMemo(() => {
    if (!incidence) return null;
    const r = rHat(incidence.theta_deg, incidence.phi_deg);
    const origin: [number, number, number] = [c[0] + r[0] * dist, c[1] + r[1] * dist, c[2] + r[2] * dist];
    const k = propagationDir(incidence.theta_deg, incidence.phi_deg);
    const e = polarizationVector(props.polarization, incidence.theta_deg, incidence.phi_deg);
    const kLen = R * 0.5;
    return { origin, k, e, kLen };
  }, [incidence, props.polarization, c, dist, R]);

  return (
    <Scene3D bounds={fit} height={props.height} overlay={props.overlay}>
      {props.mesh && <SolidMesh mesh={props.mesh} />}
      <PointCloud points={incPts} color={col.soft} size={3} />
      {obsPts && <PointCloud points={obsPts} color={col.ink} size={2} />}
      {arrows && (
        <>
          <Arrow origin={arrows.origin} dir={arrows.k} length={arrows.kLen} color={col.accent} thickness={R * 0.014} />
          <Arrow origin={arrows.origin} dir={arrows.e} length={R * 0.32} color={col.ink} thickness={R * 0.01} />
          <Html position={[arrows.origin[0] + arrows.k[0] * arrows.kLen * 0.5, arrows.origin[1] + arrows.k[1] * arrows.kLen * 0.5, arrows.origin[2] + arrows.k[2] * arrows.kLen * 0.5]} center style={{ pointerEvents: 'none' }}>
            <span className="scene-label" style={{ color: col.accent, marginLeft: 26 }}>k̂</span>
          </Html>
          <Html position={[arrows.origin[0] + arrows.e[0] * R * 0.36, arrows.origin[1] + arrows.e[1] * R * 0.36, arrows.origin[2] + arrows.e[2] * R * 0.36]} center style={{ pointerEvents: 'none' }}>
            <span className="scene-label" style={{ color: col.ink, marginLeft: 16 }}>ê</span>
          </Html>
        </>
      )}
    </Scene3D>
  );
}

/** What the arrows and dots of the preview mean (shown in the view menu). */
export function PreviewLegend({ showObs }: { showObs: boolean }) {
  const i18n = useT();
  const col = SCENE[useUi((s) => s.theme)];
  return (
    <div className="stack menu-note" style={{ gap: 6 }}>
      <span className="row">
        <span style={{ background: col.accent, width: 16, height: 3 }} />
        {i18n.setup.legendDir}
      </span>
      <span className="row">
        <span style={{ background: col.ink, width: 16, height: 3 }} />
        {i18n.setup.legendPol}
      </span>
      {showObs && (
        <span className="row">
          <span className="dot" style={{ background: col.ink, margin: '0 5px 0 4px' }} />
          {i18n.setup.legendObs}
        </span>
      )}
    </div>
  );
}
