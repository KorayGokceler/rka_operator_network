#pragma once
// Quadrature representation of the RWG basis functions (for radiation / receive patterns, MLFMA
// aggregation/disaggregation and near-field evaluation in other modules).
//
// For basis n and rule point q on triangle T (T = T+ first, then T-):
//   r     : physical point
//   wf    : w_q * A_T * f_n(r)     (3-vector)
//   wdiv  : w_q * A_T * div f_n    (scalar, = +-w_q * l_n)
// so that  int_S f_n(r) g(r) dS ~= sum_q wf_q g(r_q),  int_S div f_n g dS ~= sum_q wdiv_q g(r_q).
//
// The EFIE matrix element between two well separated basis functions evaluated with the same rule is
//   Z_mn = j k eta0 sum_{p,q} [ wf_m(p).wf_n(q) - wdiv_m(p) wdiv_n(q)/k^2 ] G(r_p, r_q),
// i.e. exactly the `far_points`-rule entries produced by Assembler for far triangle pairs.
#include <vector>

#include "rka/geometry/mesh.hpp"
#include "rka/geometry/rwg.hpp"
#include "rka/types.hpp"

namespace rka::mom {

struct RwgQuadPoint {
  Vec3 r;
  Vec3 wf;
  double wdiv;
};

// Points of basis n: 2*points_per_triangle entries (T+ first). Thread safe, no allocation.
void basis_quadrature(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, index_t n, int points_per_triangle,
                      std::vector<RwgQuadPoint>& out);

// Precomputed SoA table for all bases: entry (n, i), i in [0, 2*np), is at index n*2*np + i.
struct RwgQuadTable {
  int points_per_triangle = 0;
  index_t n_basis = 0;
  std::vector<double> x, y, z;     // positions
  std::vector<double> fx, fy, fz;  // wf
  std::vector<double> div;         // wdiv
  index_t points_per_basis() const { return std::ptrdiff_t{2} * points_per_triangle; }
  index_t offset(index_t n) const { return n * points_per_basis(); }
};

RwgQuadTable build_rwg_quad_table(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, int points_per_triangle);

}  // namespace rka::mom
