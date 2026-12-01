#include "rka/geometry/rwg.hpp"

#include <stdexcept>

namespace rka::geometry {

RwgBasis build_rwg(const TriangleMesh& mesh, const MeshTopology& topo, const RwgOptions& opt) {
  if (opt.strict_manifold && topo.n_nonmanifold_edges > 0)
    throw std::runtime_error("build_rwg: mesh has non-manifold edges (junctions are not supported)");
  RwgBasis b;
  const std::size_t n = static_cast<std::size_t>(topo.n_interior_edges);
  b.tri_plus.resize(n); b.tri_minus.resize(n);
  b.vert_plus.resize(n); b.vert_minus.resize(n);
  b.edge_v0.resize(n); b.edge_v1.resize(n); b.edge_id.resize(n);
  b.length.resize(n);
  b.local_plus.resize(n); b.local_minus.resize(n);
  b.tri_rwg.assign(3 * mesh.triangles.size(), -1);

  // RWG numbering: interior edges in topology order (= first appearance when scanning triangles).
  std::size_t k = 0;
  for (std::size_t e = 0; e < static_cast<std::size_t>(topo.n_edges); ++e) {
    if (topo.edge_ntri[e] != 2) continue;
    const std::int32_t tp = topo.edge_tris[e][0], tm = topo.edge_tris[e][1];
    int ip = -1, im = -1;
    for (int i = 0; i < 3; ++i) {
      if (topo.tri_edges[static_cast<std::size_t>(tp)][static_cast<std::size_t>(i)] == static_cast<std::int32_t>(e)) ip = i;
      if (topo.tri_edges[static_cast<std::size_t>(tm)][static_cast<std::size_t>(i)] == static_cast<std::int32_t>(e)) im = i;
    }
    const Tri& Tp = mesh.triangles[static_cast<std::size_t>(tp)];
    const Tri& Tm = mesh.triangles[static_cast<std::size_t>(tm)];
    b.tri_plus[k] = tp; b.tri_minus[k] = tm;
    b.vert_plus[k] = Tp[static_cast<std::size_t>(ip)];
    b.vert_minus[k] = Tm[static_cast<std::size_t>(im)];
    b.local_plus[k] = static_cast<std::int8_t>(ip);
    b.local_minus[k] = static_cast<std::int8_t>(im);
    b.edge_v0[k] = Tp[static_cast<std::size_t>((ip + 1) % 3)];
    b.edge_v1[k] = Tp[static_cast<std::size_t>((ip + 2) % 3)];
    b.edge_id[k] = static_cast<std::int32_t>(e);
    b.length[k] = (mesh.vertices[static_cast<std::size_t>(b.edge_v0[k])] - mesh.vertices[static_cast<std::size_t>(b.edge_v1[k])]).norm();
    b.tri_rwg[3 * static_cast<std::size_t>(tp) + static_cast<std::size_t>(ip)] = static_cast<std::int32_t>(k);
    b.tri_rwg[3 * static_cast<std::size_t>(tm) + static_cast<std::size_t>(im)] = static_cast<std::int32_t>(k);
    ++k;
  }
  return b;
}

}  // namespace rka::geometry
