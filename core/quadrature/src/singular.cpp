#include "rka/quadrature/singular.hpp"

#include <algorithm>
#include <cmath>

namespace rka::quad {

TriangleFrame TriangleFrame::make(const Vec3& a, const Vec3& b, const Vec3& c) {
  TriangleFrame f;
  f.v[0] = a; f.v[1] = b; f.v[2] = c;
  const Vec3 cr = (b - a).cross(c - a);
  const double nn = cr.norm();
  f.area = 0.5 * nn;
  f.n = nn > 0 ? Vec3(cr / nn) : Vec3(Vec3::UnitZ());
  f.centroid = (a + b + c) / 3.0;
  f.size = 0;
  for (int i = 0; i < 3; ++i) {
    const Vec3 e = f.v[(i + 2) % 3] - f.v[(i + 1) % 3];
    f.len[i] = e.norm();
    f.t[i] = f.len[i] > 0 ? Vec3(e / f.len[i]) : Vec3(Vec3::UnitX());
    f.u[i] = f.t[i].cross(f.n);
    f.size = std::max(f.size, f.len[i]);
  }
  return f;
}

void static_integrals(const TriangleFrame& f, const Vec3& r, unsigned flags, StaticIntegrals& out) {
  const bool want_vector = flags & kVector, want_gradient = flags & kGradient, want_R = flags & kRTerm;
  double d = f.n.dot(r - f.v[0]);
  const double dtol = 1e-12 * f.size;
  if (std::abs(d) < dtol) d = 0.0;  // in-plane: principal value for the solid-angle term
  const double ad = std::abs(d);
  const double tiny2 = std::max(1e-28 * f.size * f.size, 1e-300);

  double I0 = 0, beta_sum = 0;
  Vec3 vin = Vec3::Zero(), kin = Vec3::Zero(), ein = Vec3::Zero();
  double sumpJ = 0;
  for (int i = 0; i < 3; ++i) {
    const Vec3 am = f.v[(i + 1) % 3] - r, ap = f.v[(i + 2) % 3] - r;
    const double p = am.dot(f.u[i]);
    const double lm = am.dot(f.t[i]), lp = ap.dot(f.t[i]);
    const double R0sq = p * p + d * d;
    const double Rm = std::sqrt(lm * lm + R0sq), Rp = std::sqrt(lp * lp + R0sq);
    double L = 0.0;
    if (lm >= 0.0) L = std::log((Rp + lp) / (Rm + lm));
    else if (lp <= 0.0) L = std::log((Rm - lm) / (Rp - lp));
    else L = std::log((Rp + lp) * (Rm - lm) / std::max(R0sq, tiny2));
    // When the observation point is on the edge (R0 = 0) the products below -> 0 (p L, R0^2 L).
    const bool degenerate = R0sq < tiny2;
    I0 += degenerate ? 0.0 : p * L;
    if (R0sq > 0.0) {
      const double bm = std::atan2(p * lm, R0sq + ad * Rm), bp = std::atan2(p * lp, R0sq + ad * Rp);
      beta_sum += bp - bm;
    }
    const double Ji = 0.5 * (lp * Rp - lm * Rm + (degenerate ? 0.0 : R0sq * L));
    if (want_vector) vin += f.u[i] * Ji;
    if (want_R) {
      sumpJ += p * Ji;
      const double Ei = 0.25 * (lp * Rp * Rp * Rp - lm * Rm * Rm * Rm) + 0.375 * R0sq * (lp * Rp - lm * Rm) +
                        (degenerate ? 0.0 : 0.375 * R0sq * R0sq * L);
      ein += f.u[i] * Ei;
    }
    if (want_gradient) kin += f.u[i] * L;
  }
  I0 -= ad * beta_sum;
  out.I0 = I0;
  if (want_vector) out.V1 = vin - d * f.n * I0;
  if (want_R) {
    out.IR = (sumpJ + d * d * I0) / 3.0;
    out.VR = ein / 3.0 - d * f.n * out.IR;
  }
  if (want_gradient) {
    out.omega = d == 0.0 ? 0.0 : (d > 0 ? beta_sum : -beta_sum);
    out.K0 = kin + f.n * out.omega;
  }
}

cplx green_remainder(double k, double R) {
  const double x = k * R;
  const double pref = k / (4.0 * PI);  // Gr = pref * [ (e^{-jx} - 1 + x^2/2)/x ]
  if (x < 0.1) {
    const double x2 = x * x;
    // real: (cos x - 1 + x^2/2)/x = x^3/24 - x^5/720 + x^7/40320 - x^9/3628800 ; imag: -sin(x)/x
    const double re = x * x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0 - x2 * (1.0 / 40320.0 - x2 / 3628800.0)));
    const double im = -(1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 / 362880.0))));
    return cplx(re, im) * pref;
  }
  const double re = std::cos(x) - 1.0 + 0.5 * x * x;
  return cplx(re, -std::sin(x)) * (pref / x);
}

cplx gradient_green_remainder(double k, double R) {
  const double x = k * R;
  if (R < 1e-300) return cplx(0.0, 0.0);  // (r-r') gr is bounded; multiplied by (r-r') = 0
  double re = 0.0, im = 0.0;
  if (x < 0.4) {
    // re = sum_{n>=2} (-1)^n (1-2n) x^{2n}/(2n)!  ;  im = sum_{m>=1} (-1)^m 2m x^{2m+1}/(2m+1)!
    const double x2 = x * x;
    // coefficients: n=2: -3/24 ; n=3: +5/720 ; n=4: -7/40320 ; n=5: +9/3628800 ; n=6: -11/479001600
    re = x2 * x2 * (-3.0 / 24.0 + x2 * (5.0 / 720.0 + x2 * (-7.0 / 40320.0 + x2 * (9.0 / 3628800.0 + x2 * (-11.0 / 479001600.0)))));
    // m=1: -2/6 ; m=2: +4/120 ; m=3: -6/5040 ; m=4: +8/362880 ; m=5: -10/39916800
    im = x * x2 * (-2.0 / 6.0 + x2 * (4.0 / 120.0 + x2 * (-6.0 / 5040.0 + x2 * (8.0 / 362880.0 + x2 * (-10.0 / 39916800.0)))));
  } else {
    re = std::cos(x) + x * std::sin(x) - 1.0 - 0.5 * x * x;
    im = x * std::cos(x) - std::sin(x);
  }
  return cplx(re, im) / (4.0 * PI * R * R * R);
}

void green_integrals_direct(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule, cplx& Is, CVec3& Iv) {
  Is = 0;
  Iv.setZero();
  for (int q = 0; q < rule.size(); ++q) {
    const Vec3 rp = map_point(rule, q, f.v[0], f.v[1], f.v[2]);
    const double R = (r - rp).norm();
    const cplx g = std::exp(cplx(0.0, -k * R)) / (4.0 * PI * R) * (rule.w[static_cast<std::size_t>(q)] * f.area);
    Is += g;
    Iv += g * rp.cast<cplx>();
  }
}

void green_integrals_extracted(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule, cplx& Is, CVec3& Iv) {
  StaticIntegrals s;
  static_integrals(f, r, kVector | kRTerm, s);
  const double inv4pi = 1.0 / (4.0 * PI), c2 = -k * k / (8.0 * PI);
  cplx is = s.I0 * inv4pi + c2 * s.IR;
  Vec3 ivr = (r * s.I0 + s.V1) * inv4pi + c2 * (r * s.IR + s.VR);  // int r' [1/(4 pi R) - k^2 R/(8 pi)]
  CVec3 iv = ivr.cast<cplx>();
  for (int q = 0; q < rule.size(); ++q) {
    const Vec3 rp = map_point(rule, q, f.v[0], f.v[1], f.v[2]);
    const double R = (r - rp).norm();
    const cplx g = green_remainder(k, R) * (rule.w[static_cast<std::size_t>(q)] * f.area);
    is += g;
    iv += g * rp.cast<cplx>();
  }
  Is = is;
  Iv = iv;
}

CVec3 gradient_green_direct(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule) {
  CVec3 W = CVec3::Zero();
  for (int q = 0; q < rule.size(); ++q) {
    const Vec3 rp = map_point(rule, q, f.v[0], f.v[1], f.v[2]);
    const Vec3 dr = r - rp;
    const double R = dr.norm();
    const cplx g = (1.0 + J * (k * R)) * std::exp(cplx(0.0, -k * R)) / (4.0 * PI * R * R * R);
    W += (g * (rule.w[static_cast<std::size_t>(q)] * f.area)) * dr.cast<cplx>();
  }
  return W;
}

CVec3 gradient_green_extracted(const TriangleFrame& f, double k, const Vec3& r, const TriRule& rule) {
  StaticIntegrals s;
  static_integrals(f, r, kGradient | kVector, s);
  CVec3 W = (s.K0 / (4.0 * PI) - (k * k / (8.0 * PI)) * s.V1).cast<cplx>();
  for (int q = 0; q < rule.size(); ++q) {
    const Vec3 rp = map_point(rule, q, f.v[0], f.v[1], f.v[2]);
    const Vec3 dr = r - rp;
    const double R = dr.norm();
    const cplx g = gradient_green_remainder(k, R) * (rule.w[static_cast<std::size_t>(q)] * f.area);
    W += g * dr.cast<cplx>();
  }
  return W;
}

}  // namespace rka::quad
