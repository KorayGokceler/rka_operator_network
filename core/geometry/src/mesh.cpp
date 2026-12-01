#include "rka/geometry/mesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rka::geometry {

void TriangleMesh::compute_geometry() {
  const std::size_t nt = triangles.size();
  area.resize(nt);
  centroid.resize(nt);
  normal.resize(nt);
#pragma omp parallel for schedule(static)
  for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(nt); ++i) {
    const Tri& t = triangles[static_cast<std::size_t>(i)];
    const Vec3& a = vertices[t[0]];
    const Vec3& b = vertices[t[1]];
    const Vec3& c = vertices[t[2]];
    const Vec3 cr = (b - a).cross(c - a);
    const double n2 = cr.norm();
    area[static_cast<std::size_t>(i)] = 0.5 * n2;
    centroid[static_cast<std::size_t>(i)] = (a + b + c) / 3.0;
    normal[static_cast<std::size_t>(i)] = n2 > 0 ? Vec3(cr / n2) : Vec3(Vec3::Zero());
  }
}

void TriangleMesh::bounding_box(Vec3& lo, Vec3& hi) const {
  lo = Vec3::Constant(std::numeric_limits<double>::max());
  hi = Vec3::Constant(std::numeric_limits<double>::lowest());
  for (const Vec3& v : vertices) {
    lo = lo.cwiseMin(v);
    hi = hi.cwiseMax(v);
  }
  if (vertices.empty()) {
    lo.setZero();
    hi.setZero();
  }
}

void TriangleMesh::scale(double s) {
  for (Vec3& v : vertices) v *= s;
}

index_t TriangleMesh::remove_unused_vertices() {
  std::vector<std::int32_t> remap(vertices.size(), -1);
  for (const Tri& t : triangles)
    for (int k = 0; k < 3; ++k) remap[static_cast<std::size_t>(t[k])] = 0;
  std::int32_t next = 0;
  for (std::size_t i = 0; i < remap.size(); ++i)
    if (remap[i] == 0) remap[i] = next++;
    else remap[i] = -1;
  const index_t removed = static_cast<index_t>(vertices.size()) - next;
  if (removed == 0) return 0;
  std::vector<Vec3> nv(static_cast<std::size_t>(next));
  for (std::size_t i = 0; i < remap.size(); ++i)
    if (remap[i] >= 0) nv[static_cast<std::size_t>(remap[i])] = vertices[i];
  vertices.swap(nv);
  for (Tri& t : triangles)
    for (int k = 0; k < 3; ++k) t[k] = remap[static_cast<std::size_t>(t[k])];
  return removed;
}

index_t TriangleMesh::remove_degenerate_triangles(double rel_tol) {
  Vec3 lo, hi;
  bounding_box(lo, hi);
  const double diag2 = (hi - lo).squaredNorm();
  const double amin = rel_tol * diag2;
  std::size_t w = 0;
  for (std::size_t i = 0; i < triangles.size(); ++i) {
    const Tri& t = triangles[i];
    bool ok = t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
    if (ok) {
      const double a = 0.5 * (vertices[t[1]] - vertices[t[0]]).cross(vertices[t[2]] - vertices[t[0]]).norm();
      ok = a > amin;
    }
    if (ok) triangles[w++] = t;
  }
  const index_t removed = static_cast<index_t>(triangles.size() - w);
  triangles.resize(w);
  return removed;
}

double TriangleMesh::total_area() const {
  double s = 0;
  for (double a : area) s += a;
  return s;
}

double TriangleMesh::signed_volume() const {
  if (vertices.empty()) return 0.0;
  const Vec3 o = vertices[0];
  double v = 0;
  for (const Tri& t : triangles) {
    const Vec3 a = vertices[t[0]] - o, b = vertices[t[1]] - o, c = vertices[t[2]] - o;
    v += a.dot(b.cross(c));
  }
  return v / 6.0;
}

}  // namespace rka::geometry
