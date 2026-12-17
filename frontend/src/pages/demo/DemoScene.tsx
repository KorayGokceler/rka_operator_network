import { useEffect, useMemo, type ReactNode } from 'react';
import * as THREE from 'three';
import type { MeshData } from '../../api/types';
import { Arrow } from '../../three/Arrow';
import { Scene3D, type ViewPreset } from '../../three/Scene3D';
import { applyTriangleColors, buildSoupGeometry, type Bounds } from '../../three/meshUtils';
import { useInvalidate } from '../../three/useInvalidate';
import { directionTo, fillSoupPositions, polarizationVector, type Vec3 } from '../../lib/demo';

const NEUTRAL: [number, number, number] = [143, 172, 214];

/**
 * Triangle-soup mesh of a fixed topology whose positions and colours are rewritten in place: the geometry object
 * (and with it the camera / controls state) survives every morph and every new prediction.
 */
export function MorphMesh(props: { base: MeshData; vertices: Float32Array | null; colors: Uint8Array | null }) {
  const { base, vertices, colors } = props;
  const geometry = useMemo(() => buildSoupGeometry(base), [base]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const nt = base.triangles.length / 3;
  const neutral = useMemo(() => {
    const c = new Uint8Array(nt * 3);
    for (let i = 0; i < nt; i++) c.set(NEUTRAL, i * 3);
    return c;
  }, [nt]);

  useEffect(() => {
    const v = vertices && vertices.length === base.vertices.length ? vertices : base.vertices;
    const attr = geometry.getAttribute('position') as THREE.BufferAttribute;
    fillSoupPositions(attr.array as Float32Array, v, base.triangles);
    attr.needsUpdate = true;
    geometry.computeBoundingSphere();
  }, [geometry, vertices, base]);

  useEffect(() => {
    applyTriangleColors(geometry, colors && colors.length === nt * 3 ? colors : neutral);
  }, [geometry, colors, neutral, nt]);

  useInvalidate([geometry, vertices, colors]);
  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial vertexColors flatShading roughness={0.62} metalness={0.05} side={THREE.DoubleSide} />
    </mesh>
  );
}

/** Incident wave: arrow from the radar toward the body, plus the E-field polarisation at its tail. */
export function IncidenceArrow(props: { bounds: Bounds; thetaDeg: number; phiDeg: number; pol: 'theta' | 'phi' }) {
  const { bounds, thetaDeg, phiDeg, pol } = props;
  const r = bounds.radius;
  const geo = useMemo(() => {
    const d = directionTo(thetaDeg, phiDeg);
    const c = bounds.center;
    const origin: Vec3 = [c[0] + d[0] * r * 1.35, c[1] + d[1] * r * 1.35, c[2] + d[2] * r * 1.35];
    const dir: Vec3 = [-d[0], -d[1], -d[2]];
    const e = polarizationVector(thetaDeg, phiDeg, pol);
    return { origin, dir, e };
  }, [bounds.center, r, thetaDeg, phiDeg, pol]);
  useInvalidate([geo]);
  return (
    <group>
      <Arrow origin={geo.origin} dir={geo.dir} length={r * 0.45} color="#ffd36b" thickness={r * 0.012} />
      <Arrow origin={geo.origin} dir={geo.e} length={r * 0.18} color="#ff6b81" thickness={r * 0.008} />
    </group>
  );
}

export function DemoScene(props: {
  base: MeshData;
  bounds: Bounds;
  /** what the camera frames (defaults to `bounds`) */
  cameraBounds?: Bounds;
  vertices: Float32Array | null;
  colors: Uint8Array | null;
  incidence?: { thetaDeg: number; phiDeg: number; pol: 'theta' | 'phi' } | null;
  height: number;
  overlay?: ReactNode;
  testId?: string;
  view?: ViewPreset;
  /** title of this viewer in a PNG export (lib/snapshot) */
  snapTitle?: string;
}) {
  return (
    <div data-testid={props.testId} data-snap-title={props.snapTitle}>
      <Scene3D bounds={props.cameraBounds ?? props.bounds} height={props.height} overlay={props.overlay} view={props.view}>
        <MorphMesh base={props.base} vertices={props.vertices} colors={props.colors} />
        {props.incidence && <IncidenceArrow bounds={props.bounds} {...props.incidence} />}
      </Scene3D>
    </div>
  );
}
