#include "rka/geometry/generators.hpp"

#include <cmath>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace rka::geometry {

TriangleMesh geodesic_sphere(double radius, int n) {
  if (n < 1) throw std::invalid_argument("geodesic_sphere: frequency must be >= 1");
  const double t = 0.5 * (1.0 + std::sqrt(5.0));
  const double iv[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                            {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  const int fc[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                         {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
                         {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
  TriangleMesh m;
  m.vertices.reserve(static_cast<std::size_t>(10) * n * n + 2);
  m.triangles.reserve(static_cast<std::size_t>(20) * n * n);
  Vec3 corner[12];
  for (int i = 0; i < 12; ++i) {
    corner[i] = Vec3(iv[i][0], iv[i][1], iv[i][2]).normalized() * radius;
    m.vertices.push_back(corner[i]);
  }
  std::unordered_map<std::uint64_t, std::int32_t> edge_vert;
  auto vertex_id = [&](const int* f, int i, int j) -> std::int32_t {
    const int wa = n - i - j, wb = i, wc = j;
    const int a = f[0], b = f[1], c = f[2];
    if (wb == 0 && wc == 0) return a;
    if (wa == 0 && wc == 0) return b;
    if (wa == 0 && wb == 0) return c;
    auto make = [&](int p, int q, int wq_on_q, int wp_on_p) -> std::int32_t {
      // point on edge p-q with integer weights (wp_on_p, wq_on_q), wp+wq = n
      int lo = p, hi = q, w_hi = wq_on_q;
      if (p > q) { lo = q; hi = p; w_hi = wp_on_p; }
      const std::uint64_t key = (static_cast<std::uint64_t>(lo) * 12 + static_cast<std::uint64_t>(hi)) * (n + 1) + static_cast<std::uint64_t>(w_hi);
      auto it = edge_vert.find(key);
      if (it != edge_vert.end()) return it->second;
      const Vec3 pos = ((corner[lo] * (n - w_hi) + corner[hi] * w_hi) / n).normalized() * radius;
      const std::int32_t id = static_cast<std::int32_t>(m.vertices.size());
      m.vertices.push_back(pos);
      edge_vert.emplace(key, id);
      return id;
    };
    if (wa == 0) return make(b, c, wc, wb);
    if (wb == 0) return make(a, c, wc, wa);
    if (wc == 0) return make(a, b, wb, wa);
    const Vec3 pos = ((corner[a] * wa + corner[b] * wb + corner[c] * wc) / n).normalized() * radius;
    m.vertices.push_back(pos);
    return static_cast<std::int32_t>(m.vertices.size() - 1);
  };
  std::vector<std::int32_t> row0, row1;
  for (const auto& f : fc) {
    // Pre-create ids of all (i,j) of the face.
    std::vector<std::vector<std::int32_t>> id(static_cast<std::size_t>(n) + 1);
    for (int i = 0; i <= n; ++i) {
      id[static_cast<std::size_t>(i)].resize(static_cast<std::size_t>(n - i) + 1);
      for (int j = 0; j <= n - i; ++j) id[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = vertex_id(f, i, j);
    }
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n - i; ++j) {
        const auto I = static_cast<std::size_t>(i), Jj = static_cast<std::size_t>(j);
        m.triangles.push_back({id[I][Jj], id[I + 1][Jj], id[I][Jj + 1]});
        if (j < n - i - 1) m.triangles.push_back({id[I + 1][Jj], id[I + 1][Jj + 1], id[I][Jj + 1]});
      }
  }
  m.compute_geometry();
  if (m.signed_volume() < 0)  // safety: should not happen for the face table above
    for (index_t i = 0; i < m.n_triangles(); ++i) m.flip_triangle(i);
  m.compute_geometry();
  return m;
}

TriangleMesh icosphere(double radius, int level) {
  if (level < 0 || level > 12) throw std::invalid_argument("icosphere: level out of range");
  return geodesic_sphere(radius, 1 << level);
}

TriangleMesh sphere_by_edge_length(double radius, double h) {
  if (!(h > 0)) throw std::invalid_argument("sphere_by_edge_length: edge length must be > 0");
  const double ico_edge = 4.0 / std::sqrt(10.0 + 2.0 * std::sqrt(5.0));  // for unit circumradius
  const int n = std::max(1, static_cast<int>(std::ceil(ico_edge * radius / h)));
  return geodesic_sphere(radius, n);
}

TriangleMesh plate(double lx, double ly, int nx, int ny) {
  if (nx < 1 || ny < 1) throw std::invalid_argument("plate: nx, ny must be >= 1");
  TriangleMesh m;
  m.vertices.reserve(static_cast<std::size_t>(nx + 1) * static_cast<std::size_t>(ny + 1));
  for (int j = 0; j <= ny; ++j)
    for (int i = 0; i <= nx; ++i)
      m.vertices.emplace_back(-0.5 * lx + lx * i / nx, -0.5 * ly + ly * j / ny, 0.0);
  auto id = [&](int i, int j) { return static_cast<std::int32_t>(j * (nx + 1) + i); };
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const auto p00 = id(i, j), p10 = id(i + 1, j), p11 = id(i + 1, j + 1), p01 = id(i, j + 1);
      if ((i + j) % 2 == 0) {
        m.triangles.push_back({p00, p10, p11});
        m.triangles.push_back({p00, p11, p01});
      } else {
        m.triangles.push_back({p00, p10, p01});
        m.triangles.push_back({p10, p11, p01});
      }
    }
  m.compute_geometry();
  return m;
}

TriangleMesh box(double lx, double ly, double lz, int nx, int ny, int nz) {
  if (nx < 1 || ny < 1 || nz < 1) throw std::invalid_argument("box: divisions must be >= 1");
  TriangleMesh m;
  const int nd[3] = {nx, ny, nz};
  const double len[3] = {lx, ly, lz};
  std::map<std::array<int, 3>, std::int32_t> vid;
  auto get = [&](std::array<int, 3> ijk) {
    auto it = vid.find(ijk);
    if (it != vid.end()) return it->second;
    const std::int32_t id = static_cast<std::int32_t>(m.vertices.size());
    m.vertices.emplace_back(len[0] * (static_cast<double>(ijk[0]) / nx - 0.5), len[1] * (static_cast<double>(ijk[1]) / ny - 0.5),
                            len[2] * (static_cast<double>(ijk[2]) / nz - 0.5));
    vid.emplace(ijk, id);
    return id;
  };
  for (int axis = 0; axis < 3; ++axis)
    for (int side = 0; side < 2; ++side) {
      const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;  // u = a1, v = a2 : u x v = +axis
      const int fixed = side == 1 ? nd[axis] : 0;
      for (int i = 0; i < nd[a1]; ++i)
        for (int j = 0; j < nd[a2]; ++j) {
          auto pt = [&](int di, int dj) {
            std::array<int, 3> ijk{};
            ijk[static_cast<std::size_t>(axis)] = fixed;
            ijk[static_cast<std::size_t>(a1)] = i + di;
            ijk[static_cast<std::size_t>(a2)] = j + dj;
            return get(ijk);
          };
          std::int32_t p00 = pt(0, 0), p10 = pt(1, 0), p11 = pt(1, 1), p01 = pt(0, 1);
          if (side == 0) std::swap(p10, p01);  // reverse for the -axis face
          m.triangles.push_back({p00, p10, p11});
          m.triangles.push_back({p00, p11, p01});
        }
    }
  m.compute_geometry();
  return m;
}

TriangleMesh cube(double side, int n) { return box(side, side, side, n, n, n); }

}  // namespace rka::geometry
