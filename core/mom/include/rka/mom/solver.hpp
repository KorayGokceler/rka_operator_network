#pragma once
// Dense MoM solver: assemble + LU (Eigen PartialPivLU, multithreaded) + many right-hand sides.
#include <memory>
#include <span>
#include <vector>

#include <Eigen/LU>

#include "rka/mom/assembler.hpp"
#include "rka/mom/excitation.hpp"
#include "rka/mom/farfield.hpp"

namespace rka::mom {

struct RcsSample {
  PlaneWave incidence;
  double theta_obs = 0, phi_obs = 0;
  cplx F_theta = 0, F_phi = 0;
  double sigma_theta = 0, sigma_phi = 0;  // m^2
  // co-polarised RCS for the incident polarisation
  double sigma_copol() const { return incidence.pol == Polarization::Theta ? sigma_theta : sigma_phi; }
  double sigma_crosspol() const { return incidence.pol == Polarization::Theta ? sigma_phi : sigma_theta; }
};

class DenseMomSolver {
public:
  DenseMomSolver(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, double k,
                 Formulation form = Formulation::Auto, double alpha = 0.5, const AssemblyOptions& opt = {});
  ~DenseMomSolver();

  const Assembler& assembler() const { return asm_; }
  index_t size() const { return asm_.size(); }

  // Assemble the matrix and LU-factorise it in place (once). Timings are stored.
  void factorize();
  bool factorized() const { return lu_ != nullptr; }
  double fill_seconds() const { return t_fill_; }
  double lu_seconds() const { return t_lu_; }

  // Solve Z x = b (factorize() is called on demand).
  VectorXc solve(const VectorXc& b);
  MatrixXc solve(const MatrixXc& B);

  // Coefficients for a plane wave.
  VectorXc solve_plane_wave(const PlaneWave& w) { return solve(plane_wave_rhs(asm_, w)); }

  // Monostatic RCS sweep: for every incidence, observation direction = incidence direction.
  // Far field of both polarisations returned (F_theta, F_phi).
  std::vector<RcsSample> monostatic(std::span<const PlaneWave> waves, int farfield_points = 6);

  // Bistatic RCS for one incidence over observation directions (theta, phi in radians).
  std::vector<RcsSample> bistatic(const PlaneWave& w, std::span<const double> theta_obs, std::span<const double> phi_obs,
                                  int farfield_points = 6);

private:
  Assembler asm_;
  MatrixXc Z_;
  std::unique_ptr<Eigen::PartialPivLU<Eigen::Ref<MatrixXc>>> lu_;
  double t_fill_ = 0, t_lu_ = 0;
};

}  // namespace rka::mom
