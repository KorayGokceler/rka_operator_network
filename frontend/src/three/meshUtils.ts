import * as THREE from 'three';
import type { MeshData } from '../api/types';

export interface Bounds {
  min: [number, number, number];
  max: [number, number, number];
  center: [number, number, number];
  size: [number, number, number];
  radius: number;
}

export function computeBounds(vertices: Float32Array): Bounds {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < vertices.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = vertices[i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  }
  if (!Number.isFinite(min[0])) return boundsFrom([0, 0, 0], [1, 1, 1]);
  return boundsFrom(min, max);
}

export function boundsFrom(min: [number, number, number], max: [number, number, number]): Bounds {
  const size: [number, number, number] = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
  const center: [number, number, number] = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
  return { min, max, center, size, radius: Math.max(Math.hypot(size[0], size[1], size[2]) / 2, 1e-6) };
}

/** Indexed geometry with smooth vertex normals, directly backed by the typed arrays. */
export function buildIndexedGeometry(mesh: MeshData): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(mesh.vertices, 3));
  g.setIndex(new THREE.BufferAttribute(mesh.triangles, 1));
  g.computeVertexNormals();
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

/** Non-indexed geometry (3 vertices per triangle) used for per-triangle colouring. */
export function buildSoupGeometry(mesh: MeshData): THREE.BufferGeometry {
  const nt = mesh.triangles.length / 3;
  const pos = new Float32Array(nt * 9);
  const v = mesh.vertices;
  const t = mesh.triangles;
  for (let i = 0; i < nt; i++) {
    for (let c = 0; c < 3; c++) {
      const vi = t[i * 3 + c] * 3;
      const o = i * 9 + c * 3;
      pos[o] = v[vi];
      pos[o + 1] = v[vi + 1];
      pos[o + 2] = v[vi + 2];
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(nt * 9).fill(128), 3, true));
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

/** Write per-triangle RGB bytes (nt*3) into the soup geometry colour attribute (3 vertices each). */
export function applyTriangleColors(g: THREE.BufferGeometry, rgb: Uint8Array): void {
  const attr = g.getAttribute('color') as THREE.BufferAttribute;
  const arr = attr.array as Uint8Array;
  const nt = rgb.length / 3;
  for (let i = 0; i < nt; i++) {
    const r = rgb[i * 3];
    const gg = rgb[i * 3 + 1];
    const b = rgb[i * 3 + 2];
    const o = i * 9;
    arr[o] = r;
    arr[o + 1] = gg;
    arr[o + 2] = b;
    arr[o + 3] = r;
    arr[o + 4] = gg;
    arr[o + 5] = b;
    arr[o + 6] = r;
    arr[o + 7] = gg;
    arr[o + 8] = b;
  }
  attr.needsUpdate = true;
}
