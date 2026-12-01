#include <gtest/gtest.h>

#include <cmath>
#include <functional>

#include "rka/quadrature/singular.hpp"
#include "rka/quadrature/triangle_rules.hpp"

using namespace rka;
using namespace rka::quad;

namespace {
double factorial(int n) { return std::tgamma(n + 1.0); }

// Reference integrator: sub-triangles (foot, a_i, b_i) with signed areas, Duffy transform with the
// apex at the foot point of r on the plane of the triangle. f(r') -> value, integrated over S'.
template <typename F>
auto ref_integrate(const TriangleFrame& fr, const Vec3& r, int m, F f) {
  using T = decltype(f(Vec3()));
  const double d = fr.n.dot(r - fr.v[0]);
  const Vec3 foot = r - d * fr.n;
  const TriRule& g = gauss_legendre_triangle(1);  // dummy to ensure init
  (void)g;
  std::vector<double> x, w;
  gauss_legendre(m, x, w);
  T sum = T();
  bool first = true;
  for (int i = 0; i < 3; ++i) {
    const Vec3 a = fr.v[(i + 1) % 3] - foot, b = fr.v[(i + 2) % 3] - foot;
    const Vec3 cr = a.cross(b);
    const double sa = fr.n.dot(cr);  // 2 * signed area
    if (std::abs(sa) < 1e-14 * fr.size * fr.size) continue;
    for (int p = 0; p < m; ++p)
      for (int q = 0; q < m; ++q) {
        const double u = 0.5 * (x[p] + 1), v = 0.5 * (x[q] + 1);
        const double wt = 0.25 * w[p] * w[q] * std::abs(sa) * u * (sa > 0 ? 1.0 : -1.0);
        const Vec3 rp = foot + u * (a + v * (b - a));
        T val = f(rp) * wt;
        if (first) { sum = val; first = false; } else sum += val;
      }
  }
  return sum;
}
}  // namespace

TEST(TriangleRules, SumAndExactness) {
  for (int np : available_point_counts()) {
    const TriRule& r = triangle_rule(np);
    ASSERT_EQ(r.size(), np);
    double s = 0;
    for (double w : r.w) s += w;
    EXPECT_NEAR(s, 1.0, 1e-13) << np;
    for (int q = 0; q < r.size(); ++q) {
      EXPECT_NEAR(r.bary[q][0] + r.bary[q][1] + r.bary[q][2], 1.0, 1e-14);
      if (np != 13) {
        EXPECT_GT(r.w[q], 0.0) << np;
        for (int k = 0; k < 3; ++k) EXPECT_GT(r.bary[q][k], 0.0);
      }
    }
    // exact integration of l1^a l2^b : 2 a! b! / (a+b+2)!
    for (int a = 0; a <= r.degree; ++a)
      for (int b = 0; a + b <= r.degree; ++b) {
        double num = 0;
        for (int q = 0; q < r.size(); ++q) num += r.w[q] * std::pow(r.bary[q][1], a) * std::pow(r.bary[q][2], b);
        const double ex = 2.0 * factorial(a) * factorial(b) / factorial(a + b + 2);
        EXPECT_NEAR(num, ex, 2e-13) << "points " << np << " monomial " << a << "," << b;
      }
    // not exact one degree higher (sanity of the stated degree) for tabulated rules
    if (np > 1) {
      double maxerr = 0;
      const int dd = r.degree + 1;
      for (int a = 0; a <= dd; ++a) {
        const int b = dd - a;
        double num = 0;
        for (int q = 0; q < r.size(); ++q) num += r.w[q] * std::pow(r.bary[q][1], a) * std::pow(r.bary[q][2], b);
        maxerr = std::max(maxerr, std::abs(num - 2.0 * factorial(a) * factorial(b) / factorial(a + b + 2)));
      }
      EXPECT_GT(maxerr, 1e-9) << np;
    }
  }
  EXPECT_THROW(triangle_rule(5), std::invalid_argument);
  EXPECT_EQ(triangle_rule_for_degree(4).size(), 6);
  EXPECT_EQ(triangle_rule_for_degree(7).size(), 16);
  EXPECT_GE(triangle_rule_for_degree(15).degree, 15);
}

TEST(TriangleRules, CollapsedGaussLegendre) {
  for (int m : {1, 2, 5, 12}) {
    const TriRule& r = gauss_legendre_triangle(m);
    EXPECT_EQ(r.size(), m * m);
    for (int a = 0; a <= r.degree; ++a)
      for (int b = 0; a + b <= r.degree; ++b) {
        double num = 0;
        for (int q = 0; q < r.size(); ++q) num += r.w[q] * std::pow(r.bary[q][1], a) * std::pow(r.bary[q][2], b);
        EXPECT_NEAR(num, 2.0 * factorial(a) * factorial(b) / factorial(a + b + 2), 1e-13) << m << " " << a << "," << b;
      }
  }
}

namespace {
const Vec3 A(0.1, -0.2, 0.3), B(1.3, 0.1, 0.5), C(0.4, 1.1, -0.2);
}

TEST(StaticIntegrals, MatchNumericOffPlane) {
  TriangleFrame fr = TriangleFrame::make(A, B, C);
  const Vec3 centroid = fr.centroid;
  std::vector<Vec3> pts = {
      centroid + 0.3 * fr.n, centroid - 0.05 * fr.n, centroid + 2.0 * fr.n, A + 0.02 * fr.n,
      centroid + 5.0 * Vec3(0.3, -0.4, 0.8), Vec3(3, 2, 1), centroid + 0.4 * fr.n + 1.0 * fr.u[0] , B - 0.1 * fr.u[1] + 0.2 * fr.n,
      centroid + 2e-2 * fr.n + 0.1 * fr.t[0]};
  for (const Vec3& r : pts) {
    StaticIntegrals s;
    static_integrals(fr, r, kVector | kGradient | kRTerm, s);
    const double I0 = ref_integrate(fr, r, 60, [&](const Vec3& rp) { return 1.0 / (r - rp).norm(); });
    const Vec3 V1 = ref_integrate(fr, r, 60, [&](const Vec3& rp) { return Vec3((rp - r) / (r - rp).norm()); });
    const Vec3 K0 = ref_integrate(fr, r, 60, [&](const Vec3& rp) { Vec3 dr = r - rp; return Vec3(dr / std::pow(dr.norm(), 3)); });
    const double IR = ref_integrate(fr, r, 60, [&](const Vec3& rp) { return (r - rp).norm(); });
    const Vec3 VR = ref_integrate(fr, r, 60, [&](const Vec3& rp) { return Vec3((rp - r) * (r - rp).norm()); });
    EXPECT_NEAR(s.IR, IR, 1e-10 * std::abs(IR)) << r.transpose();
    EXPECT_LT((s.VR - VR).norm(), 1e-10 * (VR.norm() + 0.1)) << r.transpose();
    EXPECT_NEAR(s.I0, I0, 1e-9 * std::abs(I0) + 1e-12) << r.transpose();
    EXPECT_LT((s.V1 - V1).norm(), 1e-9 * (V1.norm() + 0.1)) << r.transpose();
    EXPECT_LT((s.K0 - K0).norm(), 1e-8 * (K0.norm() + 0.1)) << r.transpose();
  }
}

TEST(StaticIntegrals, InPlanePointsAndKnownValues) {
  // Equilateral triangle in the xy-plane, side a: at the centroid I0 = 3 r_in ln((R+a/2)/(R-a/2)).
  const double a = 2.0;
  const Vec3 v0(0, 0, 0), v1(a, 0, 0), v2(a / 2, a * std::sqrt(3.0) / 2, 0);
  TriangleFrame fr = TriangleFrame::make(v0, v1, v2);
  EXPECT_NEAR(fr.n.z(), 1.0, 1e-15);
  const double rin = a / (2 * std::sqrt(3.0)), Rc = a / std::sqrt(3.0);
  const double expect = 3 * rin * std::log((Rc + a / 2) / (Rc - a / 2));
  StaticIntegrals s;
  static_integrals(fr, fr.centroid, kVector | kGradient, s);
  EXPECT_NEAR(s.I0, expect, 1e-13);
  EXPECT_LT(s.V1.norm(), 1e-13);  // symmetric
  EXPECT_LT(s.K0.norm(), 1e-13);  // principal value vanishes at the centroid
  EXPECT_EQ(s.omega, 0.0);

  // generic in-plane points: inside, on an edge (interior of the edge), at a vertex, outside
  std::vector<Vec3> pts = {Vec3(0.7, 0.4, 0), Vec3(1.0, 0.0, 0), Vec3(0.0, 0.0, 0), v2, Vec3(3.0, 1.0, 0), Vec3(-0.5, -0.3, 0),
                           Vec3(2.0, 0.0, 0), Vec3(1.0, 0.0, 1e-14)};
  for (const Vec3& r : pts) {
    static_integrals(fr, r, kVector | kRTerm, s);
    const double I0 = ref_integrate(fr, r, 60, [&](const Vec3& rp) { return 1.0 / (r - rp).norm(); });
    const Vec3 V1 = ref_integrate(fr, r, 60, [&](const Vec3& rp) { return Vec3((rp - r) / (r - rp).norm()); });
    EXPECT_NEAR(s.I0, I0, 1e-11) << r.transpose();
    EXPECT_NEAR(s.IR, ref_integrate(fr, r, 60, [&](const Vec3& rp) { return (r - rp).norm(); }), 1e-11) << r.transpose();
    EXPECT_LT((s.V1 - V1).norm(), 1e-11) << r.transpose();
  }
}

TEST(StaticIntegrals, GradientIsMinusGradOfI0) {
  TriangleFrame fr = TriangleFrame::make(A, B, C);
  std::vector<Vec3> pts = {fr.centroid + 0.3 * fr.n, fr.centroid - 0.2 * fr.n + 0.1 * fr.t[1],
                           fr.centroid + 0.7 * fr.u[2] + 0.15 * fr.n,  // above the outside region
                           fr.centroid + 0.1 * fr.u[0],                // in-plane inside (PV)
                           fr.centroid + 1.5 * fr.u[0] - 0.2 * fr.t[0], // in-plane outside
                           Vec3(2, 3, 4)};
  const double h = 1e-5;
  for (const Vec3& r : pts) {
    StaticIntegrals s, sp, sm;
    static_integrals(fr, r, kGradient, s);
    Vec3 g;
    for (int k = 0; k < 3; ++k) {
      Vec3 e = Vec3::Zero();
      e[k] = h;
      static_integrals(fr, r + e, 0, sp);
      static_integrals(fr, r - e, 0, sm);
      g[k] = (sp.I0 - sm.I0) / (2 * h);
    }
    EXPECT_LT((s.K0 + g).norm(), 2e-7) << r.transpose() << "  K0=" << s.K0.transpose() << " -grad=" << (-g).transpose();
  }
}

TEST(StaticIntegrals, SolidAngle) {
  // unit-ish right triangle seen from far above: Omega ~ A * d / R^3
  TriangleFrame fr = TriangleFrame::make(Vec3(0, 0, 0), Vec3(1e-2, 0, 0), Vec3(0, 1e-2, 0));
  StaticIntegrals s;
  static_integrals(fr, Vec3(0.003, 0.003, 10.0), kGradient, s);
  EXPECT_NEAR(s.omega, fr.area * 10.0 / std::pow(10.0, 3) , 1e-6 * fr.area / 100);
  static_integrals(fr, Vec3(0.003, 0.003, -10.0), kGradient, s);
  EXPECT_LT(s.omega, 0);
  // observation point just above the interior: solid angle -> 2 pi
  TriangleFrame big = TriangleFrame::make(Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0));
  static_integrals(big, Vec3(0.25, 0.25, 1e-6), kGradient, s);
  EXPECT_NEAR(s.omega, 2 * PI, 1e-4);
  static_integrals(big, Vec3(0.25, 0.25, 0.0), kGradient, s);
  EXPECT_EQ(s.omega, 0.0);
}

TEST(Extraction, GreenIntegralsAccuracy) {
  TriangleFrame fr = TriangleFrame::make(A, B, C);
  const double k = 2 * PI / (10 * 1.3);  // k*h ~ 0.6 (h ~ 1.3)
  const double tests_d[] = {0.0, 0.01, 0.3};
  std::vector<Vec3> in_plane = {fr.centroid, Vec3(A + 0.3 * (B - A)), Vec3(0.5 * (A + B)), A, Vec3(fr.centroid + 0.9 * fr.u[0]), Vec3(fr.centroid + 0.05 * fr.t[0])};
  for (double dd : tests_d) {
    for (const Vec3& p0 : in_plane) {
      const Vec3 r = p0 + dd * fr.n;
      const TriRule& rem = triangle_rule(7);
      cplx Is, Isd;
      CVec3 Iv, Ivd;
      green_integrals_extracted(fr, k, r, rem, Is, Iv);
      cplx Isr = ref_integrate(fr, r, 60, [&](const Vec3& rp) { const double R = (r - rp).norm(); return std::exp(cplx(0, -k * R)) / (4 * PI * R); });
      CVec3 Ivr = ref_integrate(fr, r, 60, [&](const Vec3& rp) { const double R = (r - rp).norm(); return CVec3((std::exp(cplx(0, -k * R)) / (4 * PI * R)) * rp.cast<cplx>()); });
      EXPECT_LT(std::abs(Is - Isr) / std::abs(Isr), 5e-5) << "d=" << dd << " " << r.transpose();
      EXPECT_LT((Iv - Ivr).norm() / Ivr.norm(), 5e-5);
      // more remainder points -> better
      green_integrals_extracted(fr, k, r, triangle_rule(19), Isd, Ivd);
      EXPECT_LE(std::abs(Isd - Isr) / std::abs(Isr), std::abs(Is - Isr) / std::abs(Isr) + 1e-9);
      EXPECT_LT(std::abs(Isd - Isr) / std::abs(Isr), 1e-5);
    }
  }
  // far point: direct and extracted agree
  const Vec3 rf(5, 4, 3);
  cplx a1, a2;
  CVec3 v1, v2;
  green_integrals_direct(fr, k, rf, triangle_rule(12), a1, v1);
  green_integrals_extracted(fr, k, rf, triangle_rule(12), a2, v2);
  EXPECT_LT(std::abs(a1 - a2) / std::abs(a1), 1e-9);
  EXPECT_LT((v1 - v2).norm() / v1.norm(), 1e-9);
}

TEST(Extraction, GradientGreenOffPlane) {
  TriangleFrame fr = TriangleFrame::make(A, B, C);
  const double k = 2 * PI / (10 * 1.3);
  for (double dd : {0.05, 0.3, -0.2, 1.5}) {
    for (const Vec3& p0 : std::vector<Vec3>{fr.centroid, Vec3(fr.centroid + 0.7 * fr.u[1]), Vec3(A + 0.1 * (B - A))}) {
      const Vec3 r = p0 + dd * fr.n;
      CVec3 W = gradient_green_extracted(fr, k, r, triangle_rule(7));
      CVec3 Wr = ref_integrate(fr, r, 64, [&](const Vec3& rp) {
        const Vec3 dr = r - rp;
        const double R = dr.norm();
        return CVec3(((1.0 + J * (k * R)) * std::exp(cplx(0, -k * R)) / (4 * PI * R * R * R)) * dr.cast<cplx>());
      });
      EXPECT_LT((W - Wr).norm() / Wr.norm(), 2e-4) << dd << " " << r.transpose();
    }
  }
}

TEST(Extraction, RemainderKernels) {
  const double k = 3.7;
  for (double R : {1e-9, 1e-4, 2.7e-4, 1e-3, 0.0137, 0.2, 1.3}) {
    const cplx g = green_remainder(k, R);
    const double xx = k * R;
    const cplx ref = (std::exp(cplx(0, -xx)) - 1.0 + 0.5 * xx * xx) / (4 * PI * R);
    EXPECT_LT(std::abs(g - ref), 1e-9 * std::abs(ref) + 1e-10 * k) << R;
    const cplx gg = gradient_green_remainder(k, R);
    // reference with extended precision via series check for small R, formula for larger R
    const double x = k * R;
    const cplx ref2 = ((1.0 + J * x) * std::exp(cplx(0, -x)) - 1.0 - 0.5 * x * x) / (4 * PI * R * R * R);
    if (x > 0.05) {
      EXPECT_LT(std::abs(gg - ref2), 1e-9 * std::abs(ref2)) << R;
    } else if (x > 1e-3) {
      EXPECT_LT(std::abs(gg - ref2), 1e-7 * std::abs(ref2)) << R;
    }
  }
  EXPECT_NEAR(green_remainder(k, 0.0).imag(), -k / (4 * PI), 1e-15);
}
