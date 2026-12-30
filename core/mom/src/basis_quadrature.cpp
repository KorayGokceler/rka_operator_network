#include "rka/mom/basis_quadrature.hpp"

#include "rka/quadrature/triangle_rules.hpp"

namespace rka::mom {

void basis_quadrature(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, index_t n, int np, std::vector<RwgQuadPoint>& out) {
  const quad::TriRule& rule = quad::triangle_rule_by_count(np);
  out.resize(static_cast<std::size_t>(2) * np);
  const auto un = static_cast<std::size_t>(n);
  for (int side = 0; side < 2; ++side) {
    const std::size_t t = static_cast<std::size_t>(side == 0 ? rwg.tri_plus[un] : rwg.tri_minus[un]);
    const geometry::Tri& tr = mesh.triangles[t];
    const Vec3 v[3] = {mesh.vertices[static_cast<std::size_t>(tr[0])], mesh.vertices[static_cast<std::size_t>(tr[1])], mesh.vertices[static_cast<std::size_t>(tr[2])]};
    const Vec3& p = mesh.vertices[static_cast<std::size_t>(side == 0 ? rwg.vert_plus[un] : rwg.vert_minus[un])];
    const double sgn = side == 0 ? 1.0 : -1.0;
    const double A = mesh.area[t];
    const double c = sgn * rwg.length[un] / (2.0 * A);
    for (int q = 0; q < np; ++q) {
      RwgQuadPoint& o = out[static_cast<std::size_t>(side) * np + static_cast<std::size_t>(q)];
      o.r = quad::map_point(rule, q, v[0], v[1], v[2]);
      const double w = rule.w[static_cast<std::size_t>(q)] * A;
      o.wf = (w * c) * (o.r - p);
      o.wdiv = w * sgn * rwg.length[un] / A;
    }
  }
}

RwgQuadTable build_rwg_quad_table(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, int np) {
  RwgQuadTable tb;
  tb.points_per_triangle = np;
  tb.n_basis = rwg.size();
  const std::size_t total = static_cast<std::size_t>(rwg.size()) * static_cast<std::size_t>(2 * np);
  for (auto* v : {&tb.x, &tb.y, &tb.z, &tb.fx, &tb.fy, &tb.fz, &tb.div}) v->resize(total);
#pragma omp parallel
  {
    std::vector<RwgQuadPoint> tmp;
#pragma omp for schedule(static)
    for (std::ptrdiff_t n = 0; n < static_cast<std::ptrdiff_t>(rwg.size()); ++n) {
      basis_quadrature(mesh, rwg, n, np, tmp);
      const std::size_t off = static_cast<std::size_t>(n) * static_cast<std::size_t>(2 * np);
      for (std::size_t i = 0; i < tmp.size(); ++i) {
        tb.x[off + i] = tmp[i].r[0]; tb.y[off + i] = tmp[i].r[1]; tb.z[off + i] = tmp[i].r[2];
        tb.fx[off + i] = tmp[i].wf[0]; tb.fy[off + i] = tmp[i].wf[1]; tb.fz[off + i] = tmp[i].wf[2];
        tb.div[off + i] = tmp[i].wdiv;
      }
    }
  }
  return tb;
}

}  // namespace rka::mom
