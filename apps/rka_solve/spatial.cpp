#include "spatial.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace rka_solve {

Boxes make_boxes(const rka::geometry::PreparedMesh& pm, double target_per_box) {
  const auto n = static_cast<std::size_t>(pm.rwg.size());
  Boxes b;
  b.label.assign(n, 0);
  b.cell.assign(n, {0, 0, 0});
  if (n == 0) return b;

  std::vector<rka::Vec3> mid(n);
  rka::Vec3 lo = rka::Vec3::Constant(1e300), hi = rka::Vec3::Constant(-1e300);
  for (std::size_t i = 0; i < n; ++i) {
    mid[i] = pm.rwg.edge_midpoint(pm.mesh, static_cast<rka::index_t>(i));
    lo = lo.cwiseMin(mid[i]);
    hi = hi.cwiseMax(mid[i]);
  }
  const double extent = (hi - lo).maxCoeff();
  double L = std::sqrt(std::max(target_per_box, 1.0) * pm.stats.total_area / static_cast<double>(n));
  if (!(L > 0) || !std::isfinite(L)) L = extent > 0 ? extent : 1.0;
  b.edge = L;

  std::unordered_map<std::int64_t, int> ids;
  ids.reserve(n / 8 + 16);
  for (std::size_t i = 0; i < n; ++i) {
    std::array<int, 3> c{};
    for (int d = 0; d < 3; ++d) c[d] = static_cast<int>(std::floor((mid[i][d] - lo[d]) / L));
    b.cell[i] = c;
    const std::int64_t key = (static_cast<std::int64_t>(c[0]) * 1000003LL + c[1]) * 1000003LL + c[2];
    auto it = ids.find(key);
    if (it == ids.end()) it = ids.emplace(key, static_cast<int>(ids.size())).first;
    b.label[i] = it->second;
  }
  b.n_boxes = static_cast<int>(ids.size());
  return b;
}

}  // namespace rka_solve
