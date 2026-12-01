#pragma once
// Plane-wave excitation (docs/CONVENTIONS.md): wave arriving FROM direction (theta, phi),
// E_inc = e exp(+j k rhat(theta,phi) . r), e = theta_hat or phi_hat, |E0| = 1 V/m.
#include <span>
#include <vector>

#include "rka/mom/assembler.hpp"

namespace rka::mom {

enum class Polarization { Theta, Phi };

struct PlaneWave {
  double theta = 0;  // radians, direction the wave comes from
  double phi = 0;
  Polarization pol = Polarization::Theta;

  Vec3 propagation_dir() const { return -r_hat(theta, phi); }  // k_hat_i
  Vec3 e_hat() const { return pol == Polarization::Theta ? theta_hat(theta, phi) : phi_hat(theta, phi); }
  // Electric field phasor at point r (V/m) and magnetic field (A/m).
  CVec3 E(double k, const Vec3& r) const;
  CVec3 H(double k, const Vec3& r) const;
};

// Right-hand side vector consistent with the Assembler's formulation:
//   EFIE : V_m = int f_m . E_inc dS
//   MFIE : V_m = int f_m . (n x H_inc) dS
//   CFIE : V_m = alpha * V_EFIE + (1-alpha) * eta0 * V_MFIE
// (same weights as the matrix). `points` is the triangle rule used (0 = options.rhs_points).
VectorXc plane_wave_rhs(const Assembler& asmb, const PlaneWave& w, int points = 0);

// N x n_inc matrix, one column per incidence (efficient: shares geometry, OpenMP over basis functions).
MatrixXc plane_wave_rhs(const Assembler& asmb, std::span<const PlaneWave> waves, int points = 0);

}  // namespace rka::mom
