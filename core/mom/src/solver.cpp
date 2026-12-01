#include "rka/mom/solver.hpp"

#include <chrono>
#include <stdexcept>

namespace rka::mom {

namespace {
double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

DenseMomSolver::DenseMomSolver(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, double k, Formulation form,
                               double alpha, const AssemblyOptions& opt)
    : asm_(mesh, rwg, k, form, alpha, opt) {}

DenseMomSolver::~DenseMomSolver() = default;

void DenseMomSolver::factorize() {
  if (lu_) return;
  const double t0 = now();
  asm_.assemble_dense(Z_);
  const double t1 = now();
  lu_ = std::make_unique<Eigen::PartialPivLU<Eigen::Ref<MatrixXc>>>(Z_);  // in place, no copy
  const double t2 = now();
  t_fill_ = t1 - t0;
  t_lu_ = t2 - t1;
}

VectorXc DenseMomSolver::solve(const VectorXc& b) {
  factorize();
  return lu_->solve(b);
}

MatrixXc DenseMomSolver::solve(const MatrixXc& B) {
  factorize();
  return lu_->solve(B);
}

std::vector<RcsSample> DenseMomSolver::monostatic(std::span<const PlaneWave> waves, int farfield_points) {
  factorize();
  std::vector<RcsSample> out(waves.size());
  if (waves.empty()) return out;
  const MatrixXc V = plane_wave_rhs(asm_, waves);
  const MatrixXc X = lu_->solve(V);
  FarFieldEvaluator ff(asm_.mesh(), asm_.rwg(), asm_.k(), farfield_points);
  for (std::size_t i = 0; i < waves.size(); ++i) {
    ff.set_currents(X.col(static_cast<Eigen::Index>(i)));
    const FarField f = ff.evaluate(waves[i].theta, waves[i].phi);
    RcsSample& s = out[i];
    s.incidence = waves[i];
    s.theta_obs = waves[i].theta;
    s.phi_obs = waves[i].phi;
    s.F_theta = f.F_theta;
    s.F_phi = f.F_phi;
    s.sigma_theta = f.sigma_theta();
    s.sigma_phi = f.sigma_phi();
  }
  return out;
}

std::vector<RcsSample> DenseMomSolver::bistatic(const PlaneWave& w, std::span<const double> theta_obs, std::span<const double> phi_obs,
                                               int farfield_points) {
  if (theta_obs.size() != phi_obs.size()) throw std::invalid_argument("bistatic: theta/phi size mismatch");
  const VectorXc x = solve_plane_wave(w);
  FarFieldEvaluator ff(asm_.mesh(), asm_.rwg(), asm_.k(), farfield_points);
  ff.set_currents(x);
  const std::vector<FarField> f = ff.evaluate(theta_obs, phi_obs);
  std::vector<RcsSample> out(f.size());
  for (std::size_t i = 0; i < f.size(); ++i) {
    out[i].incidence = w;
    out[i].theta_obs = theta_obs[i];
    out[i].phi_obs = phi_obs[i];
    out[i].F_theta = f[i].F_theta;
    out[i].F_phi = f[i].F_phi;
    out[i].sigma_theta = f[i].sigma_theta();
    out[i].sigma_phi = f[i].sigma_phi();
  }
  return out;
}

}  // namespace rka::mom
