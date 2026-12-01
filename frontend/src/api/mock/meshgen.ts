/** Procedural triangle-mesh generators for the in-browser mock backend. */
import type { Geometry } from '../types';

export interface RawMesh {
  vertices: Float32Array;
  triangles: Uint32Array;
}

/* ----------------------------------------------------------------- weld utils */

/** Build an indexed mesh from a triangle soup by welding vertices on a quantised grid. */
export function weld(soup: number[], tol = 1e-7): RawMesh {
  const map = new Map<string, number>();
  const verts: number[] = [];
  const tris: number[] = [];
  const q = 1 / tol;
  for (let i = 0; i < soup.length; i += 3) {
    const x = soup[i];
    const y = soup[i + 1];
    const z = soup[i + 2];
    const key = `${Math.round(x * q)},${Math.round(y * q)},${Math.round(z * q)}`;
    let idx = map.get(key);
    if (idx === undefined) {
      idx = verts.length / 3;
      map.set(key, idx);
      verts.push(x, y, z);
    }
    tris.push(idx);
  }
  return { vertices: Float32Array.from(verts), triangles: Uint32Array.from(tris) };
}

/** Remove triangles with repeated vertex indices. */
function dropDegenerate(m: RawMesh): RawMesh {
  const t: number[] = [];
  const a = m.triangles;
  for (let i = 0; i < a.length; i += 3) {
    if (a[i] !== a[i + 1] && a[i + 1] !== a[i + 2] && a[i] !== a[i + 2]) t.push(a[i], a[i + 1], a[i + 2]);
  }
  return { vertices: m.vertices, triangles: Uint32Array.from(t) };
}

export function signedVolume(m: RawMesh): number {
  const v = m.vertices;
  const t = m.triangles;
  let vol = 0;
  for (let i = 0; i < t.length; i += 3) {
    const a = t[i] * 3;
    const b = t[i + 1] * 3;
    const c = t[i + 2] * 3;
    vol +=
      v[a] * (v[b + 1] * v[c + 2] - v[b + 2] * v[c + 1]) -
      v[a + 1] * (v[b] * v[c + 2] - v[b + 2] * v[c]) +
      v[a + 2] * (v[b] * v[c + 1] - v[b + 1] * v[c]);
  }
  return vol / 6;
}

/** Make closed meshes outward-oriented. */
export function orientOutward(m: RawMesh): RawMesh {
  if (signedVolume(m) < 0) {
    const t = m.triangles;
    for (let i = 0; i < t.length; i += 3) {
      const tmp = t[i + 1];
      t[i + 1] = t[i + 2];
      t[i + 2] = tmp;
    }
  }
  return m;
}

/* ---------------------------------------------------------------- primitives */

export function icosphere(radius: number, subdivisions: number): RawMesh {
  const t = (1 + Math.sqrt(5)) / 2;
  const base: number[][] = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  const faces: number[][] = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  const nvMax = 10 * 4 ** subdivisions + 2;
  const verts = new Float32Array(nvMax * 3);
  let nv = 0;
  const addV = (x: number, y: number, z: number): number => {
    const l = Math.hypot(x, y, z);
    verts[nv * 3] = (x / l) * radius;
    verts[nv * 3 + 1] = (y / l) * radius;
    verts[nv * 3 + 2] = (z / l) * radius;
    return nv++;
  };
  for (const b of base) addV(b[0], b[1], b[2]);
  let tris = new Uint32Array(faces.flat());
  for (let s = 0; s < subdivisions; s++) {
    const mid = new Map<number, number>();
    const out = new Uint32Array(tris.length * 4);
    const nvBefore = nv;
    const midpoint = (a: number, b: number): number => {
      const key = a < b ? a * nvMax + b : b * nvMax + a;
      let m = mid.get(key);
      if (m === undefined) {
        m = addV(
          (verts[a * 3] + verts[b * 3]) / 2,
          (verts[a * 3 + 1] + verts[b * 3 + 1]) / 2,
          (verts[a * 3 + 2] + verts[b * 3 + 2]) / 2,
        );
        mid.set(key, m);
      }
      return m;
    };
    let o = 0;
    for (let i = 0; i < tris.length; i += 3) {
      const a = tris[i];
      const b = tris[i + 1];
      const c = tris[i + 2];
      const ab = midpoint(a, b);
      const bc = midpoint(b, c);
      const ca = midpoint(c, a);
      out.set([a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca], o);
      o += 12;
    }
    void nvBefore;
    tris = out;
  }
  return { vertices: verts.slice(0, nv * 3), triangles: tris };
}

/** Subdivision level giving max edge <= target for a unit-radius icosphere scaled by r. */
export function icosphereLevelForEdge(radius: number, edge: number): number {
  // edge of icosahedron inscribed in unit sphere = 1.0515; halves each level (approximately)
  let level = 0;
  let e = 1.0515 * radius;
  while (e > edge && level < 8) {
    e /= 2;
    level++;
  }
  return level;
}

function pushQuad(soup: number[], a: number[], b: number[], c: number[], d: number[]): void {
  soup.push(...a, ...b, ...c, ...a, ...c, ...d);
}

/** Axis-aligned box [0..lx]x... centred at origin, optionally open (plate = single face). */
export function gridPlate(lx: number, ly: number, edge: number): RawMesh {
  const nx = Math.max(1, Math.ceil(lx / edge));
  const ny = Math.max(1, Math.ceil(ly / edge));
  const soup: number[] = [];
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      const x0 = -lx / 2 + (lx * i) / nx;
      const x1 = -lx / 2 + (lx * (i + 1)) / nx;
      const y0 = -ly / 2 + (ly * j) / ny;
      const y1 = -ly / 2 + (ly * (j + 1)) / ny;
      pushQuad(soup, [x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]);
    }
  }
  return weld(soup);
}

export function box(side: number, edge: number): RawMesh {
  const n = Math.max(1, Math.ceil(side / edge));
  const h = side / 2;
  const soup: number[] = [];
  const faceAxes: [number, number, number][] = [
    [0, 1, 2], [1, 2, 0], [2, 0, 1],
  ];
  for (const [ax, u, v] of faceAxes) {
    for (const sign of [-1, 1]) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const pt = (a: number, b: number): number[] => {
            const p = [0, 0, 0];
            p[ax] = sign * h;
            p[u] = -h + (side * a) / n;
            p[v] = -h + (side * b) / n;
            return p;
          };
          const q: number[][] = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)];
          pushQuad(soup, q[0], q[1], q[2], q[3]);
        }
      }
    }
  }
  return orientOutward(weld(soup));
}

/** Surface of revolution about the z axis from a (z, rho) polyline sampled by arc length. */
export function revolve(profile: [number, number][], edge: number): RawMesh {
  // resample by arc length
  const pts: [number, number][] = [profile[0]];
  let acc = 0;
  for (let i = 1; i < profile.length; i++) {
    const [z0, r0] = profile[i - 1];
    const [z1, r1] = profile[i];
    const seg = Math.hypot(z1 - z0, r1 - r0);
    const n = Math.max(1, Math.ceil(seg / edge));
    for (let k = 1; k <= n; k++) pts.push([z0 + ((z1 - z0) * k) / n, r0 + ((r1 - r0) * k) / n]);
    acc += seg;
  }
  void acc;
  const rmax = Math.max(...pts.map((p) => p[1]), 1e-9);
  const nAround = Math.max(8, Math.ceil((2 * Math.PI * rmax) / edge));
  const soup: number[] = [];
  const P = (ring: number, k: number): number[] => {
    const [z, r] = pts[ring];
    const a = (2 * Math.PI * (k % nAround)) / nAround;
    return [r * Math.cos(a), r * Math.sin(a), z];
  };
  for (let i = 0; i < pts.length - 1; i++) {
    for (let k = 0; k < nAround; k++) {
      const a = P(i, k);
      const b = P(i, k + 1);
      const c = P(i + 1, k + 1);
      const d = P(i + 1, k);
      soup.push(...a, ...b, ...c, ...a, ...c, ...d);
    }
  }
  return orientOutward(dropDegenerate(weld(soup)));
}

function sampleCurve(f: (s: number) => [number, number], n = 200): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= n; i++) out.push(f(i / n));
  return out;
}

/* ------------------------------------------------------------- shape catalog */

export function generateShape(shape: string, p: Record<string, number>, edge: number): RawMesh {
  switch (shape) {
    case 'sphere': {
      const r = p.radius ?? 1;
      return icosphere(r, icosphereLevelForEdge(r, edge));
    }
    case 'plate':
      return gridPlate(p.length ?? 1, p.width ?? 1, edge);
    case 'cube':
      return box(p.side ?? 1, edge);
    case 'cylinder': {
      const r = p.radius ?? 0.5;
      const l = p.length ?? 2;
      return revolve(
        [
          [-l / 2, 0],
          [-l / 2, r],
          [l / 2, r],
          [l / 2, 0],
        ],
        edge,
      );
    }
    case 'ogive': {
      const R = p.radius ?? 0.5;
      const L = p.length ?? 2;
      const rho = (R * R + L * L) / (2 * R);
      const prof = sampleCurve((s) => {
        const x = L * s;
        return [x - L / 2, Math.max(0, Math.sqrt(Math.max(rho * rho - (L - x) * (L - x), 0)) + R - rho)];
      });
      return revolve([...prof, [L / 2, 0]], edge);
    }
    case 'double_ogive': {
      const R = p.radius ?? 0.5;
      const L = p.length ?? 2;
      const half = L / 2;
      const rho = (R * R + half * half) / (2 * R);
      const prof = sampleCurve((s) => {
        const x = half * s;
        return [x - half, Math.max(0, Math.sqrt(Math.max(rho * rho - (half - x) * (half - x), 0)) + R - rho)];
      });
      const mirrored = prof
        .slice(0, -1)
        .reverse()
        .map(([z, r]): [number, number] => [-z, r]);
      return revolve([...prof, ...mirrored], edge);
    }
    case 'almond': {
      const R = p.radius ?? 0.4;
      const L = p.length ?? 2;
      const prof = sampleCurve((s) => {
        const body = Math.pow(Math.sin(Math.PI * Math.pow(s, 0.8)), 1.1);
        return [L * s - L / 2, R * body * (0.35 + 0.65 * (1 - s) ** 0.6)];
      });
      return revolve(prof, edge);
    }
    case 'cone_sphere': {
      const R = p.radius ?? 0.5;
      const alpha = ((p.half_angle_deg ?? 12) * Math.PI) / 180;
      const c = R / Math.sin(alpha);
      const zt = c - R * Math.sin(alpha);
      const rt = R * Math.cos(alpha);
      const cone: [number, number][] = [
        [0, 0],
        [zt, rt],
      ];
      const arcStart = Math.atan2(rt, zt - c); // angle of tangent point from sphere centre
      const arc = sampleCurve((s) => {
        const a = arcStart * (1 - s); // sweep to the axis at +z
        return [c + R * Math.cos(a), R * Math.sin(a)];
      }, 120);
      return revolve([...cone, ...arc.slice(1)], edge);
    }
    default:
      throw new Error(`Bilinmeyen şekil: ${shape}`);
  }
}

/* -------------------------------------------------------------------- stats */

export interface MeshStats {
  n_vertices: number;
  n_triangles: number;
  n_edges: number;
  closed: boolean;
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  max_edge_m: number;
  mean_edge_m: number;
}

export function meshStats(m: RawMesh): MeshStats {
  const nv = m.vertices.length / 3;
  const nt = m.triangles.length / 3;
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < nv; i++) {
    for (let k = 0; k < 3; k++) {
      const x = m.vertices[i * 3 + k];
      if (x < min[k]) min[k] = x;
      if (x > max[k]) max[k] = x;
    }
  }
  const edgeCount = new Map<number, number>();
  let maxE = 0;
  let sumE = 0;
  let nE = 0;
  const len = (a: number, b: number): number =>
    Math.hypot(
      m.vertices[a * 3] - m.vertices[b * 3],
      m.vertices[a * 3 + 1] - m.vertices[b * 3 + 1],
      m.vertices[a * 3 + 2] - m.vertices[b * 3 + 2],
    );
  for (let i = 0; i < nt; i++) {
    for (let e = 0; e < 3; e++) {
      const a = m.triangles[i * 3 + e];
      const b = m.triangles[i * 3 + ((e + 1) % 3)];
      const key = a < b ? a * nv + b : b * nv + a;
      const c = edgeCount.get(key);
      if (c === undefined) {
        edgeCount.set(key, 1);
        const l = len(a, b);
        if (l > maxE) maxE = l;
        sumE += l;
        nE++;
      } else {
        edgeCount.set(key, c + 1);
      }
    }
  }
  let closed = true;
  for (const c of edgeCount.values()) {
    if (c !== 2) {
      closed = false;
      break;
    }
  }
  return {
    n_vertices: nv,
    n_triangles: nt,
    n_edges: edgeCount.size,
    closed,
    bbox_min: min,
    bbox_max: max,
    max_edge_m: maxE,
    mean_edge_m: nE ? sumE / nE : 0,
  };
}

export type GeometryRecord = Geometry;

/* ------------------------------------------------------------------ importers */

export function parseObj(text: string, scale: number): RawMesh {
  const v: number[] = [];
  const t: number[] = [];
  for (const line of text.split(/\r?\n/)) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === 'v') v.push(+parts[1] * scale, +parts[2] * scale, +parts[3] * scale);
    else if (parts[0] === 'f') {
      const idx = parts.slice(1).map((s) => {
        const i = parseInt(s.split('/')[0], 10);
        return i < 0 ? v.length / 3 + i : i - 1;
      });
      for (let k = 1; k + 1 < idx.length; k++) t.push(idx[0], idx[k], idx[k + 1]);
    }
  }
  if (!t.length) throw new Error('OBJ dosyasında üçgen bulunamadı');
  return { vertices: Float32Array.from(v), triangles: Uint32Array.from(t) };
}

export function parseStl(buf: ArrayBuffer, scale: number): RawMesh {
  const text = new TextDecoder().decode(buf.slice(0, Math.min(buf.byteLength, 256)));
  const soup: number[] = [];
  if (text.trimStart().startsWith('solid') && text.includes('facet')) {
    const full = new TextDecoder().decode(buf);
    const re = /vertex\s+(\S+)\s+(\S+)\s+(\S+)/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(full))) soup.push(+m[1] * scale, +m[2] * scale, +m[3] * scale);
  } else {
    const dv = new DataView(buf);
    const n = dv.getUint32(80, true);
    let off = 84;
    for (let i = 0; i < n; i++) {
      off += 12;
      for (let k = 0; k < 9; k++, off += 4) soup.push(dv.getFloat32(off, true) * scale);
      off += 2;
    }
  }
  if (!soup.length) throw new Error('STL dosyasında üçgen bulunamadı');
  return weld(soup);
}
