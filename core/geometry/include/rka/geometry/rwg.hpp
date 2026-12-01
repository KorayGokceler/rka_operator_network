#pragma once
// Rao-Wilton-Glisson basis set on a triangle mesh (SoA layout).
//
//   f_n(r) = +(l_n / 2A+) (r - p+)   on T+   (p+ = free vertex of T+)
//   f_n(r) = -(l_n / 2A-) (r - p-)   on T-
//   div f_n = +l_n / A+  on T+,  -l_n / A-  on T-
// Current flows from T+ to T-. Only interior manifold edges carry unknowns.
#include <vector>

#include "rka/geometry/mesh.hpp"
#include "rka/geometry/topology.hpp"

namespace rka::geometry {

struct RwgBasis {
  std::vector<std::int32_t> tri_plus, tri_minus;    // T+ / T- triangle ids
  std::vector<std::int32_t> vert_plus, vert_minus;  // free vertex ids p+ / p-
  std::vector<std::int32_t> edge_v0, edge_v1;       // shared edge vertex ids (v0 -> v1 is CCW in T+)
  std::vector<std::int32_t> edge_id;                // index into MeshTopology edges
  std::vector<double> length;                       // edge length l_n
  std::vector<std::int8_t> local_plus, local_minus; // local index (0..2) of the free vertex in T+ / T-
  // 3 entries per triangle: tri_rwg[3*t+i] = RWG id of the edge opposite local vertex i, or -1.
  std::vector<std::int32_t> tri_rwg;

  index_t size() const { return static_cast<index_t>(tri_plus.size()); }

  // RWG attached to local edge i of triangle t (edge opposite local vertex i), or -1.
  index_t rwg_of(index_t t, int i) const { return tri_rwg[static_cast<std::size_t>(3 * t + i)]; }

  // +1 if triangle t is T+ of basis n, -1 if it is T-, 0 otherwise.
  int sign_in(index_t n, index_t t) const {
    const auto un = static_cast<std::size_t>(n);
    return tri_plus[un] == t ? +1 : (tri_minus[un] == t ? -1 : 0);
  }

  // Basis function value on side (+1 -> T+, -1 -> T-) at point r (assumed on that triangle).
  // Requires mesh.compute_geometry() to have been called.
  Vec3 f(const TriangleMesh& mesh, index_t n, int side, const Vec3& r) const {
    const auto un = static_cast<std::size_t>(n);
    const std::size_t t = static_cast<std::size_t>(side > 0 ? tri_plus[un] : tri_minus[un]);
    const Vec3& p = mesh.vertices[static_cast<std::size_t>(side > 0 ? vert_plus[un] : vert_minus[un])];
    return (side > 0 ? 1.0 : -1.0) * length[un] / (2.0 * mesh.area[t]) * (r - p);
  }
  // Surface divergence on side (+1 / -1).
  double div(const TriangleMesh& mesh, index_t n, int side) const {
    const auto un = static_cast<std::size_t>(n);
    const std::size_t t = static_cast<std::size_t>(side > 0 ? tri_plus[un] : tri_minus[un]);
    return (side > 0 ? 1.0 : -1.0) * length[un] / mesh.area[t];
  }
  // Centre of the shared edge.
  Vec3 edge_midpoint(const TriangleMesh& mesh, index_t n) const {
    const auto un = static_cast<std::size_t>(n);
    return 0.5 * (mesh.vertices[static_cast<std::size_t>(edge_v0[un])] + mesh.vertices[static_cast<std::size_t>(edge_v1[un])]);
  }
};

struct RwgOptions {
  // If true, throw when non-manifold edges (> 2 triangles) are present; otherwise those edges
  // simply carry no unknown (a warning is the caller's responsibility, see MeshStats).
  bool strict_manifold = false;
};

// Requires mesh geometry (areas) not strictly; topology must correspond to the current mesh.
RwgBasis build_rwg(const TriangleMesh& mesh, const MeshTopology& topo, const RwgOptions& opt = {});

}  // namespace rka::geometry
