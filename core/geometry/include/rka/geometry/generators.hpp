#pragma once
// Procedural meshes for tests and benchmarks. All closed meshes have OUTWARD normals,
// all returned meshes have derived geometry (areas, normals, ...) computed.
#include "rka/geometry/mesh.hpp"

namespace rka::geometry {

// Geodesic sphere: icosahedron whose faces are divided into frequency^2 triangles, vertices projected
// onto the sphere. 20*frequency^2 triangles, 10*frequency^2+2 vertices, 30*f^2 edges.
TriangleMesh geodesic_sphere(double radius, int frequency);

// Classic icosphere, frequency = 2^level (level 0 = icosahedron; 20*4^level triangles).
TriangleMesh icosphere(double radius, int level);

// Geodesic sphere whose edge length is approximately `edge_length` (frequency chosen as
// ceil(1.0515 R / h), so that the longest edges are close to / below the target).
TriangleMesh sphere_by_edge_length(double radius, double edge_length);

// lx x ly rectangle in the plane z = 0 centred at the origin, nx x ny cells, 2 triangles per cell
// (alternating diagonals). Normal = +z.
TriangleMesh plate(double lx, double ly, int nx, int ny);

// Axis aligned box centred at the origin with nx*ny*nz-subdivided faces (closed, outward normals).
TriangleMesh box(double lx, double ly, double lz, int nx, int ny, int nz);

// Cube of the given side, n divisions per edge.
TriangleMesh cube(double side, int n);

}  // namespace rka::geometry
