#pragma once
// Triangle surface mesh with derived per-triangle data.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Geometry>  // Vector3::cross
#include "rka/types.hpp"

namespace rka::geometry {

using Tri = std::array<std::int32_t, 3>;

struct TriangleMesh {
  std::vector<Vec3> vertices;  // Nv
  std::vector<Tri> triangles;  // Nt (vertex ids, CCW seen from the side the normal points to)

  // Derived data (valid after compute_geometry()).
  std::vector<double> area;     // Nt
  std::vector<Vec3> centroid;   // Nt
  std::vector<Vec3> normal;     // Nt, unit normal (right-hand rule on vertex order)

  index_t n_vertices() const { return static_cast<index_t>(vertices.size()); }
  index_t n_triangles() const { return static_cast<index_t>(triangles.size()); }

  // (Re)compute area / centroid / normal of every triangle. Degenerate triangles get a zero normal.
  void compute_geometry();

  // Vertex coordinates of triangle t.
  std::array<Vec3, 3> tri_vertices(index_t t) const {
    const Tri& tr = triangles[static_cast<std::size_t>(t)];
    return {vertices[tr[0]], vertices[tr[1]], vertices[tr[2]]};
  }

  // Axis aligned bounding box.
  void bounding_box(Vec3& lo, Vec3& hi) const;

  // Multiply all coordinates by s (does not recompute derived data; call compute_geometry()).
  void scale(double s);

  // Reverse the orientation of triangle t (swaps vertices 1 and 2).
  void flip_triangle(index_t t) { std::swap(triangles[static_cast<std::size_t>(t)][1], triangles[static_cast<std::size_t>(t)][2]); }

  // Remove vertices that no triangle references (renumbers triangles). Returns number removed.
  index_t remove_unused_vertices();

  // Remove triangles with a repeated vertex id or with area <= rel_tol * (bbox diagonal)^2.
  // Returns number removed. Derived data is invalidated: call compute_geometry().
  index_t remove_degenerate_triangles(double rel_tol = 1e-14);

  // Total surface area (requires derived data).
  double total_area() const;
  // Enclosed signed volume, meaningful only for closed surfaces (positive for outward normals).
  double signed_volume() const;
};

}  // namespace rka::geometry
