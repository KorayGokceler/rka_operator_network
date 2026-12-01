import { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import type { MeshData } from '../api/types';
import { applyTriangleColors, buildIndexedGeometry, buildSoupGeometry, type Bounds } from './meshUtils';
import { useInvalidate } from './useInvalidate';

export const EDGE_LIMIT = 400_000;

export function SolidMesh(props: {
  mesh: MeshData;
  wireframe?: boolean;
  edges?: boolean;
  color?: string;
  opacity?: number;
}) {
  const geometry = useMemo(() => buildIndexedGeometry(props.mesh), [props.mesh]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const nt = props.mesh.triangles.length / 3;
  const edgesGeo = useMemo(
    () => (props.edges && nt <= EDGE_LIMIT ? new THREE.EdgesGeometry(geometry, 28) : null),
    [geometry, props.edges, nt],
  );
  useEffect(() => () => edgesGeo?.dispose(), [edgesGeo]);
  useInvalidate([props.wireframe, props.edges, props.color, props.opacity, geometry]);
  const opacity = props.opacity ?? 1;
  return (
    <group>
      <mesh geometry={geometry}>
        <meshStandardMaterial
          color={props.color ?? '#8fb4e6'}
          roughness={0.55}
          metalness={0.15}
          side={THREE.DoubleSide}
          transparent={opacity < 1}
          opacity={opacity}
          depthWrite={opacity >= 1}
          polygonOffset
          polygonOffsetFactor={1}
          polygonOffsetUnits={1}
        />
      </mesh>
      {props.wireframe && (
        <mesh geometry={geometry}>
          <meshBasicMaterial color="#0b1a2e" wireframe transparent opacity={0.55} />
        </mesh>
      )}
      {edgesGeo && (
        <lineSegments geometry={edgesGeo}>
          <lineBasicMaterial color="#ffd36b" />
        </lineSegments>
      )}
    </group>
  );
}

/** Mesh with a colour per triangle (flat shaded, non-indexed). `colors` is nt*3 bytes. */
export function ColoredMesh(props: { mesh: MeshData; colors: Uint8Array | null }) {
  const geometry = useMemo(() => buildSoupGeometry(props.mesh), [props.mesh]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  useEffect(() => {
    if (props.colors && props.colors.length === (props.mesh.triangles.length / 3) * 3) {
      applyTriangleColors(geometry, props.colors);
    }
  }, [geometry, props.colors, props.mesh]);
  useInvalidate([props.colors, geometry]);
  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial vertexColors flatShading roughness={0.7} metalness={0.0} side={THREE.DoubleSide} />
    </mesh>
  );
}

export function BoundsBox({ bounds, color = '#4fb3ff' }: { bounds: Bounds; color?: string }) {
  const helper = useMemo(
    () => new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max)), new THREE.Color(color)),
    [bounds, color],
  );
  useEffect(() => () => helper.dispose(), [helper]);
  return <primitive object={helper} />;
}

export function WorldAxes({ size }: { size: number }) {
  const obj = useMemo(() => new THREE.AxesHelper(size), [size]);
  useEffect(() => () => obj.dispose(), [obj]);
  return <primitive object={obj} />;
}
