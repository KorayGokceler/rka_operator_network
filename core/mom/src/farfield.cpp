#include "rka/mom/farfield.hpp"

#include <cmath>
#include <stdexcept>

#include "rka/quadrature/triangle_rules.hpp"

namespace rka::mom {

FarFieldEvaluator::FarFieldEvaluator(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, double k, int points)
    : mesh_(mesh), rwg_(rwg), k_(k) {
  const quad::TriRule& rule = quad::triangle_rule_by_count(points);
  nq_ = rule.size();
  const std::size_t nt = mesh.triangles.size();
  pos_.resize(3 * static_cast<std::size_t>(nq_) * nt);
  wgt_.resize(static_cast<std::size_t>(nq_) * nt);
  cur_.assign(3 * static_cast<std::size_t>(nq_) * nt, cplx(0));
#pragma omp parallel for schedule(static)
  for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(nt); ++t) {
    const geometry::Tri& tr = mesh.triangles[static_cast<std::size_t>(t)];
    for (int q = 0; q < nq_; ++q) {
      const Vec3 r = quad::map_point(rule, q, mesh.vertices[static_cast<std::size_t>(tr[0])], mesh.vertices[static_cast<std::size_t>(tr[1])],
                                     mesh.vertices[static_cast<std::size_t>(tr[2])]);
      const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(nq_) + static_cast<std::size_t>(q);
      for (int c = 0; c < 3; ++c) pos_[3 * idx + static_cast<std::size_t>(c)] = r[c];
      wgt_[idx] = rule.w[static_cast<std::size_t>(q)] * mesh.area[static_cast<std::size_t>(t)];
    }
  }
}

void FarFieldEvaluator::set_currents(const VectorXc& coeffs) {
  if (coeffs.size() != rwg_.size()) throw std::invalid_argument("FarFieldEvaluator::set_currents: size mismatch");
  const std::size_t nt = mesh_.triangles.size();
#pragma omp parallel for schedule(static)
  for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(nt); ++t) {
    const std::size_t ut = static_cast<std::size_t>(t);
    const geometry::Tri& tr = mesh_.triangles[ut];
    for (int q = 0; q < nq_; ++q) {
      const std::size_t idx = ut * static_cast<std::size_t>(nq_) + static_cast<std::size_t>(q);
      const Vec3 r(pos_[3 * idx], pos_[3 * idx + 1], pos_[3 * idx + 2]);
      cplx J3[3] = {0, 0, 0};
      for (int i = 0; i < 3; ++i) {
        const index_t n = rwg_.rwg_of(t, i);
        if (n < 0) continue;
        const double c = rwg_.sign_in(n, t) * rwg_.length[static_cast<std::size_t>(n)] / (2.0 * mesh_.area[ut]);
        const Vec3 d = r - mesh_.vertices[static_cast<std::size_t>(tr[static_cast<std::size_t>(i)])];
        const cplx a = coeffs[n] * c;
        for (int cc = 0; cc < 3; ++cc) J3[cc] += a * d[cc];
      }
      for (int cc = 0; cc < 3; ++cc) cur_[3 * idx + static_cast<std::size_t>(cc)] = J3[cc];
    }
  }
}

void FarFieldEvaluator::evaluate_serial(double theta, double phi, FarField& out) const {
  const Vec3 rh = r_hat(theta, phi), th = theta_hat(theta, phi), ph = phi_hat(theta, phi);
  cplx N[3] = {0, 0, 0};
  const std::size_t np = wgt_.size();
  for (std::size_t i = 0; i < np; ++i) {
    const double a = k_ * (rh[0] * pos_[3 * i] + rh[1] * pos_[3 * i + 1] + rh[2] * pos_[3 * i + 2]);
    const cplx e(std::cos(a) * wgt_[i], std::sin(a) * wgt_[i]);
    for (int c = 0; c < 3; ++c) N[c] += e * cur_[3 * i + static_cast<std::size_t>(c)];
  }
  const cplx pref = cplx(0.0, -k_ * phys::eta0 / (4.0 * PI));
  out.F_theta = pref * (th[0] * N[0] + th[1] * N[1] + th[2] * N[2]);
  out.F_phi = pref * (ph[0] * N[0] + ph[1] * N[1] + ph[2] * N[2]);
}

FarField FarFieldEvaluator::evaluate(double theta, double phi) const {
  const Vec3 rh = r_hat(theta, phi), th = theta_hat(theta, phi), ph = phi_hat(theta, phi);
  double nr[3] = {0, 0, 0}, ni[3] = {0, 0, 0};
  const std::ptrdiff_t np = static_cast<std::ptrdiff_t>(wgt_.size());
#pragma omp parallel for schedule(static) reduction(+ : nr[:3], ni[:3]) if (np > 20000)
  for (std::ptrdiff_t i = 0; i < np; ++i) {
    const std::size_t u = static_cast<std::size_t>(i);
    const double a = k_ * (rh[0] * pos_[3 * u] + rh[1] * pos_[3 * u + 1] + rh[2] * pos_[3 * u + 2]);
    const cplx e(std::cos(a) * wgt_[u], std::sin(a) * wgt_[u]);
    for (int c = 0; c < 3; ++c) {
      const cplx v = e * cur_[3 * u + static_cast<std::size_t>(c)];
      nr[c] += v.real();
      ni[c] += v.imag();
    }
  }
  const cplx N[3] = {cplx(nr[0], ni[0]), cplx(nr[1], ni[1]), cplx(nr[2], ni[2])};
  const cplx pref = cplx(0.0, -k_ * phys::eta0 / (4.0 * PI));
  FarField out;
  out.F_theta = pref * (th[0] * N[0] + th[1] * N[1] + th[2] * N[2]);
  out.F_phi = pref * (ph[0] * N[0] + ph[1] * N[1] + ph[2] * N[2]);
  return out;
}

std::vector<FarField> FarFieldEvaluator::evaluate(std::span<const double> theta, std::span<const double> phi) const {
  if (theta.size() != phi.size()) throw std::invalid_argument("FarFieldEvaluator::evaluate: size mismatch");
  std::vector<FarField> out(theta.size());
#pragma omp parallel for schedule(dynamic, 1)
  for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(theta.size()); ++i)
    evaluate_serial(theta[static_cast<std::size_t>(i)], phi[static_cast<std::size_t>(i)], out[static_cast<std::size_t>(i)]);
  return out;
}

Eigen::Matrix<cplx, Eigen::Dynamic, 3> currents_at_centroids(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg,
                                                              const VectorXc& coeffs) {
  const std::ptrdiff_t nt = static_cast<std::ptrdiff_t>(mesh.triangles.size());
  Eigen::Matrix<cplx, Eigen::Dynamic, 3> Jc(nt, 3);
#pragma omp parallel for schedule(static)
  for (std::ptrdiff_t t = 0; t < nt; ++t) {
    const std::size_t ut = static_cast<std::size_t>(t);
    const geometry::Tri& tr = mesh.triangles[ut];
    cplx acc[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
      const index_t n = rwg.rwg_of(t, i);
      if (n < 0) continue;
      const double c = rwg.sign_in(n, t) * rwg.length[static_cast<std::size_t>(n)] / (2.0 * mesh.area[ut]);
      const Vec3 d = mesh.centroid[ut] - mesh.vertices[static_cast<std::size_t>(tr[static_cast<std::size_t>(i)])];
      for (int cc = 0; cc < 3; ++cc) acc[cc] += coeffs[n] * (c * d[cc]);
    }
    for (int cc = 0; cc < 3; ++cc) Jc(t, cc) = acc[cc];
  }
  return Jc;
}

}  // namespace rka::mom
