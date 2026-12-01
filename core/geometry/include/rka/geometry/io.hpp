#pragma once
// Mesh readers / writers: Gmsh .msh (ASCII v2.2 / v4.x), STL (ASCII + binary), Wavefront OBJ.
#include <string>

#include "rka/geometry/mesh.hpp"

namespace rka::geometry {

// Gmsh ASCII v2.2, v4.0 and v4.1. Only 3-node triangles (element type 2) are read; all other element
// types are ignored. Vertices not used by any triangle are dropped.
TriangleMesh read_gmsh(const std::string& path);

// STL (ASCII or binary, auto-detected). Duplicate vertices are welded using a tolerance
// weld_tol_rel * (bbox diagonal).
TriangleMesh read_stl(const std::string& path, double weld_tol_rel = 1e-9);

// Wavefront OBJ: 'v' and 'f' records; polygons are split as fans, negative indices supported.
TriangleMesh read_obj(const std::string& path);

// Dispatch on the (case-insensitive) extension .msh / .stl / .obj, multiply coordinates by `scale`,
// remove unused vertices and degenerate triangles, compute derived geometry.
TriangleMesh load_mesh(const std::string& path, double scale = 1.0);

// Weld vertices closer than tol (grid hashing); remaps triangles. Returns the number of merged vertices.
index_t weld_vertices(TriangleMesh& mesh, double tol);

// Debug writer.
void write_obj(const std::string& path, const TriangleMesh& mesh);

}  // namespace rka::geometry
