#pragma once
// Rokhlin translation function  T_L(k-hat . D-hat) = sum_{l=0}^{L} (-j)^l (2l+1) h_l^(2)(kD) P_l(k-hat . D-hat)
// with exp(+j w t):  G(D + d) = e^{-jk|D+d|}/(4 pi |D+d|) = (-jk / 16 pi^2) int e^{-jk khat.d} T_L(khat . Dhat) d^2 khat,
// D = (observation box centre) - (source box centre).
#include <vector>

#include "rka/mlfma/sampling.hpp"
#include "rka/types.hpp"

namespace rka::mlfma {

// c_l = (-j)^l (2l+1) h_l^(2)(x), l = 0..L, x = k D
void translation_coefficients(double x, int L, std::vector<cplx>& c);

// sum_l c_l P_l(cosg)
cplx translation_eval(const std::vector<cplx>& c, double cosg);

// Table of T on all samples of `g` for the displacement D (re / im: S entries each), R = float or double.
template <class R>
void translation_table(const SphereGrid& g, double k, const Vec3& D, int L, R* re, R* im);

// Indicator of the single precision rounding noise of the translation: eps_float * max_l |c_l| * kD. The pointwise values of
// T_L reach |c_L| >> 1/kD when L > kD, the rounding error of float patterns times T is white noise of that size, which is
// only averaged down by the sphere quadrature. Values below ~1e-3 are harmless for 3 digits.
double translation_noise_ratio(double kD, int L);

}  // namespace rka::mlfma
