#include "rka/mom/excitation.hpp"

#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace rka::mom {

CVec3 PlaneWave::E(double k, const Vec3& r) const {
  const Vec3 rh = r_hat(theta, phi);
  return e_hat().cast<cplx>() * std::exp(cplx(0.0, k * rh.dot(r)));
}

CVec3 PlaneWave::H(double k, const Vec3& r) const {
  const Vec3 kh = propagation_dir();
  return (kh.cross(e_hat()) / phys::eta0).cast<cplx>() * std::exp(cplx(0.0, k * r_hat(theta, phi).dot(r)));
}

VectorXc plane_wave_rhs(const Assembler& a, const PlaneWave& w, int points) {
  const PlaneWave ws[1] = {w};
  return plane_wave_rhs(a, std::span<const PlaneWave>(ws, 1), points).col(0);
}

MatrixXc plane_wave_rhs(const Assembler& a, std::span<const PlaneWave> waves, int points) {
  const auto& mesh = a.mesh();
  const auto& rwg = a.rwg();
  const quad::TriRule& rule = quad::triangle_rule_by_count(points > 0 ? points : a.options().rhs_points);
  const std::size_t ninc = waves.size();
  const index_t N = rwg.size();
  MatrixXc V = MatrixXc::Zero(N, static_cast<Eigen::Index>(ninc));
  if (ninc == 0 || N == 0) return V;

  struct Inc {
    Vec3 rh;     // observation-direction unit vector (phase direction)
    Vec3 e;      // E amplitude direction
    Vec3 hvec;   // k_hat x e  (= eta0 * H amplitude)
  };
  std::vector<Inc> inc(ninc);
  for (std::size_t i = 0; i < ninc; ++i) {
    inc[i].rh = r_hat(waves[i].theta, waves[i].phi);
    inc[i].e = waves[i].e_hat();
    inc[i].hvec = waves[i].propagation_dir().cross(inc[i].e);
  }
  const double wE = a.weight_efie();
  const double cH = a.weight_mfie() / phys::eta0;  // coefficient of n x (k_hat x e)
  const double k = a.k();
  const int nq = rule.size();
  const int nthreads = a.options().num_threads;

#pragma omp parallel for schedule(static) if (N > 64) num_threads(nthreads > 0 ? nthreads : omp_get_max_threads())
  for (index_t n = 0; n < N; ++n) {
    const auto un = static_cast<std::size_t>(n);
    for (int side = 0; side < 2; ++side) {
      const std::size_t t = static_cast<std::size_t>(side == 0 ? rwg.tri_plus[un] : rwg.tri_minus[un]);
      const geometry::Tri& tr = mesh.triangles[t];
      const Vec3 v[3] = {mesh.vertices[static_cast<std::size_t>(tr[0])], mesh.vertices[static_cast<std::size_t>(tr[1])],
                         mesh.vertices[static_cast<std::size_t>(tr[2])]};
      const Vec3& p = mesh.vertices[static_cast<std::size_t>(side == 0 ? rwg.vert_plus[un] : rwg.vert_minus[un])];
      const double sgn = side == 0 ? 1.0 : -1.0;
      const double c = sgn * rwg.length[un] / (2.0 * mesh.area[t]);
      const Vec3& nt = mesh.normal[t];
      for (int q = 0; q < nq; ++q) {
        const Vec3 r = quad::map_point(rule, q, v[0], v[1], v[2]);
        const double wq = rule.w[static_cast<std::size_t>(q)] * mesh.area[t] * c;
        const Vec3 fv = r - p;
        for (std::size_t i = 0; i < ninc; ++i) {
          const double ph = k * inc[i].rh.dot(r);
          const cplx e(std::cos(ph), std::sin(ph));
          double proj = 0;
          if (wE != 0.0) proj += wE * fv.dot(inc[i].e);
          if (cH != 0.0) proj += cH * fv.dot(nt.cross(inc[i].hvec));
          V(n, static_cast<Eigen::Index>(i)) += wq * proj * e;
        }
      }
    }
  }
  return V;
}

}  // namespace rka::mom
