import { useMemo } from 'react';
import * as THREE from 'three';
import { Html } from '@react-three/drei';
import type { MeshData, Polarization } from '../api/types';
import { Scene3D } from './Scene3D';
import { SolidMesh } from './MeshObjects';
import { Arrow } from './Arrow';
import { boundsFrom, type Bounds } from './meshUtils';
import { type IncidenceAngle, polarizationVector, propagationDir, rHat } from '../lib/angles';
import { tr } from '../i18n/tr';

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
  height?: number;
}) {
  const { bounds, incidence } = props;
  const R = bounds.radius;
  const fit = useMemo(
    () => boundsFrom(
      [bounds.center[0] - R * 2.4, bounds.center[1] - R * 2.4, bounds.center[2] - R * 2.4],
      [bounds.center[0] + R * 2.4, bounds.center[1] + R * 2.4, bounds.center[2] + R * 2.4],
    ),
    [bounds, R],
  );
  const dist = R * 2.1;
  const c = bounds.center;

  const incPts = useMemo(() => dirPoints(props.allIncidences, dist, c), [props.allIncidences, dist, c]);
  const obsPts = useMemo(
    () => (props.observations ? dirPoints(props.observations, R * 1.75, c) : null),
    [props.observations, R, c],
  );

  const arrows = useMemo(() => {
    if (!incidence) return null;
    const r = rHat(incidence.theta_deg, incidence.phi_deg);
    const origin: [number, number, number] = [c[0] + r[0] * dist, c[1] + r[1] * dist, c[2] + r[2] * dist];
    const k = propagationDir(incidence.theta_deg, incidence.phi_deg);
    const e = polarizationVector(props.polarization, incidence.theta_deg, incidence.phi_deg);
    const kLen = dist - R * 0.95;
    return { origin, k, e, kLen };
  }, [incidence, props.polarization, c, dist, R]);

  return (
    <Scene3D bounds={fit} height={props.height ?? 440}>
      {props.mesh && <SolidMesh mesh={props.mesh} color="#7f9fc7" opacity={0.78} />}
      <PointCloud points={incPts} color="#9fb3d1" size={3} />
      {obsPts && <PointCloud points={obsPts} color="#3ecf8e" size={3} />}
      {arrows && (
        <>
          <Arrow origin={arrows.origin} dir={arrows.k} length={arrows.kLen} color="#4fb3ff" thickness={R * 0.035} />
          <Arrow origin={arrows.origin} dir={arrows.e} length={R * 0.8} color="#ff9f43" thickness={R * 0.03} />
          <Html position={[arrows.origin[0] + arrows.k[0] * arrows.kLen * 0.5, arrows.origin[1] + arrows.k[1] * arrows.kLen * 0.5, arrows.origin[2] + arrows.k[2] * arrows.kLen * 0.5]} center style={{ pointerEvents: 'none' }}>
            <span className="overlay-card" style={{ color: '#4fb3ff', whiteSpace: 'nowrap', marginLeft: 22 }}>k̂</span>
          </Html>
          <Html position={[arrows.origin[0] + arrows.e[0] * R * 0.8, arrows.origin[1] + arrows.e[1] * R * 0.8, arrows.origin[2] + arrows.e[2] * R * 0.8]} center style={{ pointerEvents: 'none' }}>
            <span className="overlay-card" style={{ color: '#ff9f43', whiteSpace: 'nowrap', marginLeft: 16 }}>ê</span>
          </Html>
        </>
      )}
    </Scene3D>
  );
}

export function PreviewLegend({ showObs }: { showObs: boolean }) {
  return (
    <div className="row wrap small muted" style={{ gap: 14 }}>
      <span className="row" style={{ gap: 6 }}>
        <span className="chip sw" style={{ background: '#4fb3ff', width: 14, height: 4, padding: 0, border: 0 }} />
        {tr.setup.legendDir}
      </span>
      <span className="row" style={{ gap: 6 }}>
        <span className="chip sw" style={{ background: '#ff9f43', width: 14, height: 4, padding: 0, border: 0 }} />
        {tr.setup.legendPol}
      </span>
      {showObs && (
        <span className="row" style={{ gap: 6 }}>
          <span className="dot" style={{ background: '#3ecf8e' }} />
          {tr.setup.legendObs}
        </span>
      )}
    </div>
  );
}
