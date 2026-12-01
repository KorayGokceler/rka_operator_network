#pragma once
// Far field, RCS and surface currents from RWG coefficients.
//
//   F(rhat) = -(j k eta0 / 4 pi) (I - rhat rhat) . int J(r') exp(+j k rhat.r') dS',   E_s ~ exp(-jkr)/r F
//   sigma_p = 4 pi |F_p|^2 / |E0|^2   (E0 = 1 V/m), p = theta or phi (receive polarisation)
#include <span>
#include <vector>

#include "rka/geometry/mesh.hpp"
#include "rka/geometry/rwg.hpp"
#include "rka/types.hpp"

namespace rka::mom {

struct FarField {
  cplx F_theta = 0, F_phi = 0;
  double sigma_theta() const { return 4.0 * PI * std::norm(F_theta); }  // m^2
  double sigma_phi() const { return 4.0 * PI * std::norm(F_phi); }      // m^2
};

class FarFieldEvaluator {
public:
  // `points` = triangle quadrature points used for the current (tabulated sizes 1,3,6,7,12,...).
  FarFieldEvaluator(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg, double k, int points = 6);

  // Cache the surface current J(r_q) at all quadrature points for coefficient vector I (size N).
  void set_currents(const VectorXc& coeffs);

  // Far field in direction (theta, phi) [rad]. OpenMP parallel over quadrature points.
  FarField evaluate(double theta, double phi) const;

  // Many directions: OpenMP parallel over directions.
  std::vector<FarField> evaluate(std::span<const double> theta, std::span<const double> phi) const;

private:
  void evaluate_serial(double theta, double phi, FarField& out) const;
  const geometry::TriangleMesh& mesh_;
  const geometry::RwgBasis& rwg_;
  double k_;
  int nq_;
  std::vector<double> pos_;   // 3 * nq * Nt : quadrature points
  std::vector<double> wgt_;   // nq * Nt     : weights * area
  std::vector<cplx> cur_;     // 3 * nq * Nt : current vectors J(r_q)
};

// Surface current density (A/m, complex phasor) at the centroid of each triangle: Nt x 3.
Eigen::Matrix<cplx, Eigen::Dynamic, 3> currents_at_centroids(const geometry::TriangleMesh& mesh, const geometry::RwgBasis& rwg,
                                                              const VectorXc& coeffs);

}  // namespace rka::mom
