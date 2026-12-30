#pragma once
// Common scalar/vector types and physical constants. See docs/CONVENTIONS.md.
#include <complex>
#include <cstdint>
#include <numbers>
#include <Eigen/Core>
#include <Eigen/Geometry>  // Vec3::cross

namespace rka {

using real  = double;
using cplx  = std::complex<double>;
using cplxf = std::complex<float>;
using index_t = std::int64_t;  // global unknown / element indices (N up to 1e7+)

using Vec3  = Eigen::Vector3d;
using CVec3 = Eigen::Vector3cd;
using VectorXc  = Eigen::VectorXcd;
using MatrixXc  = Eigen::MatrixXcd;

inline constexpr cplx J{0.0, 1.0};  // imaginary unit
inline constexpr real PI = std::numbers::pi;

namespace phys {
inline constexpr real c0   = 299792458.0;                 // m/s
inline constexpr real mu0  = 1.25663706212e-6;            // H/m
inline constexpr real eps0 = 1.0 / (mu0 * c0 * c0);       // F/m
inline constexpr real eta0 = mu0 * c0;                    // ~376.73 ohm
}  // namespace phys

inline real wavenumber(real frequency_hz) { return 2.0 * PI * frequency_hz / phys::c0; }
inline real wavelength(real frequency_hz) { return phys::c0 / frequency_hz; }

// Free-space Green's function, time convention exp(+j w t):  G(R) = exp(-j k R) / (4 pi R)
inline cplx green(real k, real R) { return std::exp(-J * (k * R)) / (4.0 * PI * R); }

// Unit vectors of the spherical system (theta from +z, phi from +x toward +y).
inline Vec3 r_hat(real th, real ph)     { return {std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)}; }
inline Vec3 theta_hat(real th, real ph) { return {std::cos(th) * std::cos(ph), std::cos(th) * std::sin(ph), -std::sin(th)}; }
inline Vec3 phi_hat(real /*th*/, real ph) { return {-std::sin(ph), std::cos(ph), 0.0}; }

}  // namespace rka
