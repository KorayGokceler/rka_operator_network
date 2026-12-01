import { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { Line } from '@react-three/drei';
import { colormapRGB, type ColormapName } from '../lib/colormap';
import { rHat } from '../lib/angles';
import { useInvalidate } from './useInvalidate';

export interface LobeGrid {
  /** theta values (deg), length nt */
  theta: number[];
  /** phi values (deg), length np */
  phi: number[];
  /** dBsm[ip][it] */
  db: number[][];
}

export function lobeRadius(db: number, floor: number, max: number, scale: number): { n: number; r: number } {
  const span = max - floor || 1;
  const n = Math.max(0, Math.min(1, (db - floor) / span));
  return { n, r: n * scale };
}

export function RcsLobe(props: {
  grid: LobeGrid;
  floorDb: number;
  maxDb: number;
  radiusScale: number;
  center: [number, number, number];
  colormap: ColormapName;
  opacity?: number;
}) {
  const { grid, floorDb, maxDb, radiusScale, center, colormap } = props;
  const nPhi = grid.phi.length;
  const nTheta = grid.theta.length;

  const computed = useMemo(() => {
    const pos = new Float32Array(nPhi * nTheta * 3);
    const col = new Float32Array(nPhi * nTheta * 3);
    for (let ip = 0; ip < nPhi; ip++) {
      for (let it = 0; it < nTheta; it++) {
        const { n, r } = lobeRadius(grid.db[ip][it], floorDb, maxDb, radiusScale);
        const d = rHat(grid.theta[it], grid.phi[ip]);
        const o = (ip * nTheta + it) * 3;
        pos[o] = center[0] + d[0] * r;
        pos[o + 1] = center[1] + d[1] * r;
        pos[o + 2] = center[2] + d[2] * r;
        const [cr, cg, cb] = colormapRGB(colormap, n);
        col[o] = cr;
        col[o + 1] = cg;
        col[o + 2] = cb;
      }
    }
    return { pos, col };
  }, [grid, floorDb, maxDb, radiusScale, center, colormap, nPhi, nTheta]);

  const surface = useMemo(() => {
    if (nPhi < 2 || nTheta < 2) return null;
    const phiStep = grid.phi.length > 1 ? grid.phi[1] - grid.phi[0] : 0;
    const wrap = Math.abs(grid.phi[nPhi - 1] + phiStep - grid.phi[0] - 360) < 1e-3;
    const idx: number[] = [];
    const nCols = wrap ? nPhi : nPhi - 1;
    for (let ip = 0; ip < nCols; ip++) {
      const ip2 = (ip + 1) % nPhi;
      for (let it = 0; it < nTheta - 1; it++) {
        const a = ip * nTheta + it;
        const b = ip2 * nTheta + it;
        const c = ip2 * nTheta + it + 1;
        const d = ip * nTheta + it + 1;
        idx.push(a, b, c, a, c, d);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(computed.pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(computed.col, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    return g;
  }, [computed, grid.phi, nPhi, nTheta]);

  useEffect(() => () => surface?.dispose(), [surface]);
  useInvalidate([surface, computed]);

  if (surface) {
    return (
      <mesh geometry={surface}>
        <meshStandardMaterial
          vertexColors
          side={THREE.DoubleSide}
          roughness={0.5}
          metalness={0.05}
          transparent
          opacity={props.opacity ?? 0.82}
        />
      </mesh>
    );
  }
  // single phi cut: draw as curve(s)
  const pts: [number, number, number][] = [];
  const cols: [number, number, number][] = [];
  for (let ip = 0; ip < nPhi; ip++) {
    for (let it = 0; it < nTheta; it++) {
      const o = (ip * nTheta + it) * 3;
      pts.push([computed.pos[o], computed.pos[o + 1], computed.pos[o + 2]]);
      cols.push([computed.col[o], computed.col[o + 1], computed.col[o + 2]]);
    }
  }
  if (pts.length < 2) return null;
  return <Line points={pts} vertexColors={cols} lineWidth={3} />;
}
