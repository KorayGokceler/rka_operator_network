#pragma once
// Edge topology, orientation handling and mesh statistics.
#include <array>
#include <string>
#include <vector>

#include "rka/geometry/mesh.hpp"

namespace rka::geometry {

// Unique-edge structure of a triangle mesh.
//
// Local edge convention: edge i of a triangle is the edge OPPOSITE to local vertex i, i.e. it joins
// local vertices (i+1)%3 -> (i+2)%3 (counter-clockwise traversal).
// Edges are numbered in order of first appearance when scanning triangles (good memory locality).
struct MeshTopology {
  std::vector<std::array<std::int32_t, 2>> edge_vertices;  // (lo, hi) vertex ids, lo < hi
  std::vector<std::array<std::int32_t, 2>> edge_tris;      // two lowest incident triangle ids (-1 if absent)
  std::vector<std::int32_t> edge_ntri;                     // number of incident triangles
  std::vector<std::array<std::int32_t, 3>> tri_edges;      // edge index of local edge i of each triangle

  index_t n_edges = 0;
  index_t n_boundary_edges = 0;     // edges with exactly 1 triangle
  index_t n_nonmanifold_edges = 0;  // edges with >= 3 triangles
  index_t n_interior_edges = 0;     // edges with exactly 2 triangles (= RWG unknowns)

  bool closed() const { return n_boundary_edges == 0 && n_nonmanifold_edges == 0 && n_edges > 0; }
  bool manifold() const { return n_nonmanifold_edges == 0; }
};

// Build the unique-edge structure (O(Nt log Nt), sort based).
MeshTopology build_topology(const TriangleMesh& mesh);

struct OrientationReport {
  bool consistent = true;            // false if the surface is non-orientable / has contradictory edges
  index_t n_components = 0;          // connected components (via manifold edges)
  index_t n_closed_components = 0;
  index_t n_flipped_consistency = 0; // triangles flipped to make orientation consistent
  index_t n_flipped_outward = 0;     // triangles flipped to make closed components outward (V > 0)
};

// Check only (does not modify the mesh): true if every manifold edge is traversed in opposite
// directions by its two triangles.
bool is_consistently_oriented(const TriangleMesh& mesh, const MeshTopology& topo);

// Propagate a consistent orientation (BFS over manifold edges) and flip closed components so that
// the signed volume is positive (outward normals). Open components keep the orientation of their
// lowest-index triangle. The topology becomes stale when triangles were flipped
// (local edge numbering changes): rebuild it with build_topology().
OrientationReport orient_surface(TriangleMesh& mesh, const MeshTopology& topo);

struct MeshStats {
  index_t n_vertices = 0, n_triangles = 0, n_edges = 0;
  index_t n_boundary_edges = 0, n_nonmanifold_edges = 0;
  index_t n_unknowns = 0;  // RWG basis functions = interior manifold edges
  bool closed = false;
  bool consistent_orientation = true;
  Vec3 bbox_min = Vec3::Zero(), bbox_max = Vec3::Zero();
  double edge_min = 0, edge_mean = 0, edge_max = 0;  // over unique edges
  double total_area = 0;
  double volume = 0;  // signed volume (meaningful for closed meshes)
};

MeshStats compute_stats(const TriangleMesh& mesh, const MeshTopology& topo);

std::string to_string(const MeshStats& s);

}  // namespace rka::geometry
