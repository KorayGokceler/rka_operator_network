#include "rka/geometry/prepare.hpp"

#include <stdexcept>

#include "rka/geometry/io.hpp"

namespace rka::geometry {

PreparedMesh prepare_mesh(TriangleMesh mesh, const PrepareOptions& opt) {
  PreparedMesh p;
  p.mesh = std::move(mesh);
  if (p.mesh.area.size() != p.mesh.triangles.size()) p.mesh.compute_geometry();
  p.topo = build_topology(p.mesh);
  if (opt.fix_orientation) {
    p.orientation = orient_surface(p.mesh, p.topo);
    if (p.orientation.n_flipped_consistency + p.orientation.n_flipped_outward > 0) {
      p.mesh.compute_geometry();
      p.topo = build_topology(p.mesh);
      p.warnings.push_back("orientation fixed: " + std::to_string(p.orientation.n_flipped_consistency) + " triangles flipped for consistency, " +
                           std::to_string(p.orientation.n_flipped_outward) + " in components flipped to outward");
    }
    if (!p.orientation.consistent) p.warnings.push_back("surface is not consistently orientable");
  }
  if (p.topo.n_nonmanifold_edges > 0) {
    const std::string msg = std::to_string(p.topo.n_nonmanifold_edges) + " non-manifold edges (>2 triangles): junctions are not supported, those edges carry no unknown";
    if (opt.strict_manifold) throw std::runtime_error(msg);
    p.warnings.push_back(msg);
  }
  RwgOptions ro;
  ro.strict_manifold = false;
  p.rwg = build_rwg(p.mesh, p.topo, ro);
  p.stats = compute_stats(p.mesh, p.topo);
  return p;
}

PreparedMesh load_prepared_mesh(const std::string& path, double scale, const PrepareOptions& opt) {
  return prepare_mesh(load_mesh(path, scale), opt);
}

}  // namespace rka::geometry
