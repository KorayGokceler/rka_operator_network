#include "rka/geometry/topology.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace rka::geometry {

namespace {
struct EdgeEntry {
  std::uint64_t key;
  std::int32_t slot;  // 3*tri + local edge
};
inline std::uint64_t edge_key(std::int32_t a, std::int32_t b) {
  if (a > b) std::swap(a, b);
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) | static_cast<std::uint32_t>(b);
}
}  // namespace

MeshTopology build_topology(const TriangleMesh& mesh) {
  const std::size_t nt = mesh.triangles.size();
  if (nt * 3 >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::runtime_error("build_topology: mesh too large for int32 slots");
  std::vector<EdgeEntry> ent(3 * nt);
  for (std::size_t t = 0; t < nt; ++t) {
    const Tri& tr = mesh.triangles[t];
    for (int i = 0; i < 3; ++i)
      ent[3 * t + i] = {edge_key(tr[(i + 1) % 3], tr[(i + 2) % 3]), static_cast<std::int32_t>(3 * t + i)};
  }
  std::sort(ent.begin(), ent.end(), [](const EdgeEntry& a, const EdgeEntry& b) {
    return a.key < b.key || (a.key == b.key && a.slot < b.slot);
  });

  // Group by key. group id per slot.
  std::vector<std::int32_t> grp(3 * nt);
  std::vector<std::size_t> gstart;  // start offsets into ent
  gstart.reserve(3 * nt / 2 + 8);
  for (std::size_t i = 0; i < ent.size(); ++i) {
    if (i == 0 || ent[i].key != ent[i - 1].key) gstart.push_back(i);
    grp[static_cast<std::size_t>(ent[i].slot)] = static_cast<std::int32_t>(gstart.size() - 1);
  }
  gstart.push_back(ent.size());
  const std::size_t ng = gstart.size() - 1;

  MeshTopology topo;
  topo.n_edges = static_cast<index_t>(ng);
  topo.edge_vertices.resize(ng);
  topo.edge_tris.resize(ng);
  topo.edge_ntri.resize(ng);
  topo.tri_edges.resize(nt);

  // Renumber edges by first appearance when scanning triangles.
  std::vector<std::int32_t> newid(ng, -1);
  std::int32_t next = 0;
  for (std::size_t t = 0; t < nt; ++t)
    for (int i = 0; i < 3; ++i) {
      const std::int32_t g = grp[3 * t + i];
      if (newid[static_cast<std::size_t>(g)] < 0) newid[static_cast<std::size_t>(g)] = next++;
      topo.tri_edges[t][static_cast<std::size_t>(i)] = newid[static_cast<std::size_t>(g)];
    }
  for (std::size_t g = 0; g < ng; ++g) {
    const std::size_t e = static_cast<std::size_t>(newid[g]);
    const std::size_t s = gstart[g], f = gstart[g + 1];
    const std::uint64_t key = ent[s].key;
    topo.edge_vertices[e] = {static_cast<std::int32_t>(key >> 32), static_cast<std::int32_t>(key & 0xffffffffu)};
    const int cnt = static_cast<int>(f - s);
    topo.edge_ntri[e] = cnt;
    topo.edge_tris[e] = {ent[s].slot / 3, cnt > 1 ? ent[s + 1].slot / 3 : -1};
    if (cnt == 1) ++topo.n_boundary_edges;
    else if (cnt == 2) ++topo.n_interior_edges;
    else ++topo.n_nonmanifold_edges;
  }
  return topo;
}

namespace {
// +1 if local edge i of triangle t runs lo->hi in the triangle's own vertex order, else -1.
inline int natural_dir(const TriangleMesh& mesh, std::size_t t, int i) {
  const Tri& tr = mesh.triangles[t];
  return tr[(i + 1) % 3] < tr[(i + 2) % 3] ? +1 : -1;
}
}  // namespace

bool is_consistently_oriented(const TriangleMesh& mesh, const MeshTopology& topo) {
  for (index_t e = 0; e < topo.n_edges; ++e) {
    if (topo.edge_ntri[static_cast<std::size_t>(e)] != 2) continue;
    const auto [t0, t1] = topo.edge_tris[static_cast<std::size_t>(e)];
    int d0 = 0, d1 = 0;
    for (int i = 0; i < 3; ++i) {
      if (topo.tri_edges[static_cast<std::size_t>(t0)][static_cast<std::size_t>(i)] == e) d0 = natural_dir(mesh, static_cast<std::size_t>(t0), i);
      if (topo.tri_edges[static_cast<std::size_t>(t1)][static_cast<std::size_t>(i)] == e) d1 = natural_dir(mesh, static_cast<std::size_t>(t1), i);
    }
    if (d0 == d1) return false;
  }
  return true;
}

OrientationReport orient_surface(TriangleMesh& mesh, const MeshTopology& topo) {
  OrientationReport rep;
  const std::size_t nt = mesh.triangles.size();
  std::vector<std::int32_t> comp(nt, -1);
  std::vector<std::uint8_t> flip(nt, 0);
  std::vector<std::int32_t> queue;
  queue.reserve(nt);
  std::vector<std::uint8_t> comp_closed;
  std::vector<std::int32_t> comp_first;  // first triangle of each component (for loops)

  for (std::size_t seed = 0; seed < nt; ++seed) {
    if (comp[seed] >= 0) continue;
    const std::int32_t cid = static_cast<std::int32_t>(comp_closed.size());
    comp_closed.push_back(1);
    comp_first.push_back(static_cast<std::int32_t>(seed));
    queue.clear();
    queue.push_back(static_cast<std::int32_t>(seed));
    comp[seed] = cid;
    for (std::size_t qi = 0; qi < queue.size(); ++qi) {
      const std::size_t t = static_cast<std::size_t>(queue[qi]);
      for (int i = 0; i < 3; ++i) {
        const std::int32_t e = topo.tri_edges[t][static_cast<std::size_t>(i)];
        if (topo.edge_ntri[static_cast<std::size_t>(e)] != 2) {
          comp_closed[static_cast<std::size_t>(cid)] = 0;
          continue;
        }
        const auto& et = topo.edge_tris[static_cast<std::size_t>(e)];
        const std::size_t nb = static_cast<std::size_t>(et[0] == static_cast<std::int32_t>(t) ? et[1] : et[0]);
        const int eff_t = natural_dir(mesh, t, i) * (flip[t] ? -1 : 1);
        int j = 0;
        for (; j < 3; ++j)
          if (topo.tri_edges[nb][static_cast<std::size_t>(j)] == e) break;
        const int nat_nb = natural_dir(mesh, nb, j);
        if (comp[nb] < 0) {
          comp[nb] = cid;
          flip[nb] = (nat_nb == eff_t) ? 1 : 0;
          queue.push_back(static_cast<std::int32_t>(nb));
        } else {
          const int eff_nb = nat_nb * (flip[nb] ? -1 : 1);
          if (eff_nb == eff_t) rep.consistent = false;  // contradictory (non-orientable)
        }
      }
    }
  }
  rep.n_components = static_cast<index_t>(comp_closed.size());

  // Outward orientation for closed components via signed volume.
  std::vector<double> vol(comp_closed.size(), 0.0);
  if (!mesh.vertices.empty()) {
    // Use a per-component reference point for numerical stability: first vertex of the seed.
    std::vector<Vec3> ref(comp_closed.size());
    for (std::size_t c = 0; c < comp_closed.size(); ++c)
      ref[c] = mesh.vertices[static_cast<std::size_t>(mesh.triangles[static_cast<std::size_t>(comp_first[c])][0])];
    for (std::size_t t = 0; t < nt; ++t) {
      const std::size_t c = static_cast<std::size_t>(comp[t]);
      if (!comp_closed[c]) continue;
      const Tri& tr = mesh.triangles[t];
      const Vec3 a = mesh.vertices[tr[0]] - ref[c], b = mesh.vertices[tr[1]] - ref[c], d = mesh.vertices[tr[2]] - ref[c];
      const double v = a.dot(b.cross(d));
      vol[c] += flip[t] ? -v : v;
    }
  }
  std::vector<std::uint8_t> flip_comp(comp_closed.size(), 0);
  for (std::size_t c = 0; c < comp_closed.size(); ++c) {
    if (comp_closed[c]) {
      ++rep.n_closed_components;
      if (vol[c] < 0) flip_comp[c] = 1;
    }
  }
  for (std::size_t t = 0; t < nt; ++t) {
    const bool fc = flip_comp[static_cast<std::size_t>(comp[t])] != 0;
    const bool f = (flip[t] != 0) != fc;
    if (flip[t]) ++rep.n_flipped_consistency;
    if (fc) ++rep.n_flipped_outward;
    if (f) mesh.flip_triangle(static_cast<index_t>(t));
  }
  return rep;
}

MeshStats compute_stats(const TriangleMesh& mesh, const MeshTopology& topo) {
  MeshStats s;
  s.n_vertices = mesh.n_vertices();
  s.n_triangles = mesh.n_triangles();
  s.n_edges = topo.n_edges;
  s.n_boundary_edges = topo.n_boundary_edges;
  s.n_nonmanifold_edges = topo.n_nonmanifold_edges;
  s.n_unknowns = topo.n_interior_edges;
  s.closed = topo.closed();
  s.consistent_orientation = is_consistently_oriented(mesh, topo);
  mesh.bounding_box(s.bbox_min, s.bbox_max);
  double mn = std::numeric_limits<double>::max(), mx = 0, sum = 0;
  for (const auto& ev : topo.edge_vertices) {
    const double l = (mesh.vertices[static_cast<std::size_t>(ev[0])] - mesh.vertices[static_cast<std::size_t>(ev[1])]).norm();
    mn = std::min(mn, l);
    mx = std::max(mx, l);
    sum += l;
  }
  if (topo.n_edges > 0) {
    s.edge_min = mn;
    s.edge_max = mx;
    s.edge_mean = sum / static_cast<double>(topo.n_edges);
  }
  for (double a : mesh.area) s.total_area += a;
  s.volume = mesh.signed_volume();
  return s;
}

std::string to_string(const MeshStats& s) {
  std::ostringstream os;
  os << "vertices=" << s.n_vertices << " triangles=" << s.n_triangles << " edges=" << s.n_edges
     << " unknowns=" << s.n_unknowns << " boundary_edges=" << s.n_boundary_edges
     << " nonmanifold_edges=" << s.n_nonmanifold_edges << " closed=" << (s.closed ? "yes" : "no")
     << " edge[min/mean/max]=" << s.edge_min << "/" << s.edge_mean << "/" << s.edge_max
     << " area=" << s.total_area;
  return os.str();
}

}  // namespace rka::geometry
