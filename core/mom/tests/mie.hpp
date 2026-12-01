#pragma once
// Test-only Mie series for a PEC sphere (Bohren & Huffman conventions, exp(-i w t) internally; only
// magnitudes are used so the time convention is irrelevant).
#include <cmath>
#include <complex>
#include <vector>

namespace mie {

using cplx = std::complex<double>;

struct Series {
  double x;                  // ka
  std::vector<cplx> a, b;    // n = 1..nmax stored at index n-1
};

// Riccati-Bessel psi_n(x) = x j_n(x) (downward recurrence), chi_n(x) = -x y_n(x) (upward), n = 0..nmax
inline void riccati(double x, int nmax, std::vector<double>& psi, std::vector<double>& chi) {
  const int nstart = nmax + 20 + static_cast<int>(1.2 * x);
  std::vector<double> p(static_cast<std::size_t>(nstart) + 2, 0.0);
  p[static_cast<std::size_t>(nstart) + 1] = 0.0;
  p[static_cast<std::size_t>(nstart)] = 1e-30;
  for (int n = nstart; n >= 1; --n) p[static_cast<std::size_t>(n) - 1] = (2.0 * n + 1.0) / x * p[static_cast<std::size_t>(n)] - p[static_cast<std::size_t>(n) + 1];
  const double scale = std::sin(x) / p[0];
  psi.assign(static_cast<std::size_t>(nmax) + 1, 0.0);
  for (int n = 0; n <= nmax; ++n) psi[static_cast<std::size_t>(n)] = p[static_cast<std::size_t>(n)] * scale;
  chi.assign(static_cast<std::size_t>(nmax) + 1, 0.0);
  double chim1 = -std::sin(x), chi0 = std::cos(x);
  chi[0] = chi0;
  for (int n = 0; n < nmax; ++n) {
    const double chip = (2.0 * n + 1.0) / x * chi[static_cast<std::size_t>(n)] - (n == 0 ? chim1 : chi[static_cast<std::size_t>(n) - 1]);
    chi[static_cast<std::size_t>(n) + 1] = chip;
  }
}

inline Series pec_sphere(double x) {
  Series s;
  s.x = x;
  const int nmax = static_cast<int>(x + 4.0 * std::cbrt(x) + 2.0) + 2;
  std::vector<double> psi, chi;
  riccati(x, nmax, psi, chi);
  s.a.resize(static_cast<std::size_t>(nmax));
  s.b.resize(static_cast<std::size_t>(nmax));
  for (int n = 1; n <= nmax; ++n) {
    const std::size_t u = static_cast<std::size_t>(n);
    const cplx xi = cplx(psi[u], -chi[u]);
    const cplx xim1 = cplx(psi[u - 1], -chi[u - 1]);
    const cplx dpsi = psi[u - 1] - n / x * psi[u];
    const cplx dxi = xim1 - static_cast<double>(n) / x * xi;
    s.a[u - 1] = dpsi / dxi;
    s.b[u - 1] = psi[u] / xi;
  }
  return s;
}

// Amplitude functions S1, S2 at scattering angle gamma (angle from the forward direction).
inline void amplitudes(const Series& s, double gamma, cplx& S1, cplx& S2) {
  const double mu = std::cos(gamma);
  const int nmax = static_cast<int>(s.a.size());
  double pi_prev = 0.0, pi_cur = 1.0;  // pi_0, pi_1
  S1 = S2 = 0;
  for (int n = 1; n <= nmax; ++n) {
    if (n > 1) {
      const double pi_next = (2.0 * n - 1.0) / (n - 1.0) * mu * pi_cur - static_cast<double>(n) / (n - 1.0) * pi_prev;
      pi_prev = pi_cur;
      pi_cur = pi_next;
    }
    const double tau = n * mu * pi_cur - (n + 1.0) * pi_prev;
    const double fac = (2.0 * n + 1.0) / (n * (n + 1.0));
    S1 += fac * (s.a[static_cast<std::size_t>(n) - 1] * pi_cur + s.b[static_cast<std::size_t>(n) - 1] * tau);
    S2 += fac * (s.a[static_cast<std::size_t>(n) - 1] * tau + s.b[static_cast<std::size_t>(n) - 1] * pi_cur);
  }
}

// Bistatic RCS (m^2) of a sphere of radius a at wavenumber k: sigma = 4 pi/k^2 |S|^2.
// Scattering plane containing E (E-plane): S2; perpendicular to E (H-plane): S1.
inline double sigma_E(const Series& s, double k, double gamma) { cplx a, b; amplitudes(s, gamma, a, b); return 4.0 * M_PI / (k * k) * std::norm(b); }
inline double sigma_H(const Series& s, double k, double gamma) { cplx a, b; amplitudes(s, gamma, a, b); return 4.0 * M_PI / (k * k) * std::norm(a); }
inline double sigma_mono(const Series& s, double k) { return sigma_H(s, k, M_PI); }

}  // namespace mie
