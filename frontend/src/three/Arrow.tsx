import { useMemo } from 'react';
import * as THREE from 'three';

/** Thick 3D arrow (cylinder shaft + cone head) from `origin` along `dir`. */
export function Arrow(props: {
  origin: [number, number, number];
  dir: [number, number, number];
  length: number;
  color: string;
  thickness?: number;
}) {
  const { origin, dir, length, color } = props;
  const r = props.thickness ?? length * 0.025;
  const head = Math.min(length * 0.28, r * 7);
  const q = useMemo(() => {
    const d = new THREE.Vector3(...dir).normalize();
    return new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d);
  }, [dir]);
  const shaft = Math.max(length - head, 1e-6);
  return (
    <group position={origin} quaternion={q}>
      <mesh position={[0, shaft / 2, 0]}>
        <cylinderGeometry args={[r, r, shaft, 12]} />
        <meshStandardMaterial color={color} roughness={0.4} emissive={color} emissiveIntensity={0.25} />
      </mesh>
      <mesh position={[0, shaft + head / 2, 0]}>
        <coneGeometry args={[r * 2.4, head, 16]} />
        <meshStandardMaterial color={color} roughness={0.4} emissive={color} emissiveIntensity={0.25} />
      </mesh>
    </group>
  );
}
