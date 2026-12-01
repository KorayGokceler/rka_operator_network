#include "rka/mlfma/translation.hpp"

#include <cmath>

namespace rka::mlfma {

void translation_coefficients(double x, int L, std::vector<cplx>& c) {
  c.resize(static_cast<std::size_t>(L) + 1);
  // h_l^(2) = j_l - j y_l by the upward recurrence h_{l+1} = (2l+1)/x h_l - h_{l-1}. (Stable for the dominant y_l part;
  // the j_l part, which is inaccurate for l > x, is negligible there.)
  const double sx = std::sin(x), cx = std::cos(x);
  const cplx h0(sx / x, cx / x);
  const cplx h1(sx / (x * x) - cx / x, cx / (x * x) + sx / x);
  cplx hm = h0, h = h1;  // h_{l-1}, h_l for l = 1
  cplx ml(1.0, 0.0);     // (-j)^l
  for (int l = 0; l <= L; ++l) {
    cplx hl;
    if (l == 0) {
      hl = h0;
    } else if (l == 1) {
      hl = h1;
    } else {
      const cplx hn = (2.0 * (l - 1) + 1.0) / x * h - hm;
      hm = h;
      h = hn;
      hl = h;
    }
    c[static_cast<std::size_t>(l)] = ml * ((2.0 * l + 1.0) * hl);
    ml *= cplx(0.0, -1.0);
  }
}

cplx translation_eval(const std::vector<cplx>& c, double x) {
  const int L = static_cast<int>(c.size()) - 1;
  double pm = 1.0, p = x;
  cplx sum = c[0];
  if (L >= 1) sum += c[1] * x;
  for (int l = 1; l < L; ++l) {
    const double pn = ((2.0 * l + 1.0) * x * p - l * pm) / (l + 1.0);
    pm = p;
    p = pn;
    sum += c[static_cast<std::size_t>(l) + 1] * p;
  }
  return sum;
}

template <class R>
void translation_table(const SphereGrid& g, double k, const Vec3& D, int L, R* re, R* im) {
  const double Dn = D.norm();
  const Vec3 Dh = D / Dn;
  std::vector<cplx> c;
  translation_coefficients(k * Dn, L, c);
  for (int i = 0; i < g.nth; ++i) {
    const double ct = g.ct[static_cast<std::size_t>(i)], st = g.st[static_cast<std::size_t>(i)];
    for (int j = 0; j < g.nph; ++j) {
      const double ph = g.phi[static_cast<std::size_t>(j)];
      const double cg = st * (std::cos(ph) * Dh[0] + std::sin(ph) * Dh[1]) + ct * Dh[2];
      const cplx v = translation_eval(c, std::max(-1.0, std::min(1.0, cg)));
      const std::size_t s = static_cast<std::size_t>(i) * static_cast<std::size_t>(g.nph) + static_cast<std::size_t>(j);
      re[s] = static_cast<R>(v.real());
      im[s] = static_cast<R>(v.imag());
    }
  }
}

template void translation_table<float>(const SphereGrid&, double, const Vec3&, int, float*, float*);
template void translation_table<double>(const SphereGrid&, double, const Vec3&, int, double*, double*);

double translation_noise_ratio(double kD, int L) {
  std::vector<cplx> c;
  translation_coefficients(kD, L, c);
  double m = 0;
  for (const auto& v : c) m = std::max(m, std::abs(v));
  return 6e-8 * m * kD;
}

}  // namespace rka::mlfma
