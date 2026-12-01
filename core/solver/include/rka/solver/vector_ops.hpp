#pragma once
// OpenMP-parallel BLAS-1 style kernels on VectorXc. Hand-written real arithmetic on the
// interleaved (re,im) doubles avoids the NaN-checking complex multiply of std::complex.
#include <algorithm>
#include <cmath>
#include <vector>
#include "rka/types.hpp"

namespace rka::solver {

inline constexpr index_t kParallelThreshold = 1 << 15;  // below this, vector ops stay serial

inline cplx cmul(cplx a, cplx b) {
  return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

namespace vec {

inline const double* rd(const VectorXc& v) { return reinterpret_cast<const double*>(v.data()); }
inline double* wr(VectorXc& v) { return reinterpret_cast<double*>(v.data()); }

// a^H b  (conjugate-linear in the first argument)
inline cplx dot(const VectorXc& a, const VectorXc& b) {
  const index_t n = a.size();
  const double* pa = rd(a);
  const double* pb = rd(b);
  double re = 0.0, im = 0.0;
#pragma omp parallel for reduction(+ : re, im) schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < n; ++i) {
    const double ar = pa[2 * i], ai = pa[2 * i + 1], br = pb[2 * i], bi = pb[2 * i + 1];
    re += ar * br + ai * bi;
    im += ar * bi - ai * br;
  }
  return {re, im};
}

inline double norm(const VectorXc& a) {
  const index_t n = a.size();
  const double* pa = rd(a);
  double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < n; ++i) s += pa[2 * i] * pa[2 * i] + pa[2 * i + 1] * pa[2 * i + 1];
  return std::sqrt(s);
}

// y += alpha * x
inline void axpy(cplx alpha, const VectorXc& x, VectorXc& y) {
  const index_t n = x.size();
  const double ar = alpha.real(), ai = alpha.imag();
  const double* px = rd(x);
  double* py = wr(y);
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < n; ++i) {
    const double xr = px[2 * i], xi = px[2 * i + 1];
    py[2 * i] += ar * xr - ai * xi;
    py[2 * i + 1] += ar * xi + ai * xr;
  }
}

// x *= alpha
inline void scale(VectorXc& x, cplx alpha) {
  const index_t n = x.size();
  const double ar = alpha.real(), ai = alpha.imag();
  double* px = wr(x);
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < n; ++i) {
    const double xr = px[2 * i], xi = px[2 * i + 1];
    px[2 * i] = ar * xr - ai * xi;
    px[2 * i + 1] = ar * xi + ai * xr;
  }
}

// out = a - b   (out may alias a or b)
inline void sub(const VectorXc& a, const VectorXc& b, VectorXc& out) {
  const index_t n = a.size();
  if (out.size() != n) out.resize(n);
  const double* pa = rd(a);
  const double* pb = rd(b);
  double* po = wr(out);
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < 2 * n; ++i) po[i] = pa[i] - pb[i];
}

// out = x   (parallel copy; out is resized if needed)
inline void copy(const VectorXc& x, VectorXc& out) {
  const index_t n = x.size();
  if (out.size() != n) out.resize(n);
  const double* px = rd(x);
  double* po = wr(out);
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < 2 * n; ++i) po[i] = px[i];
}

inline void zero(VectorXc& x) {
  const index_t n = x.size();
  double* px = wr(x);
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < 2 * n; ++i) px[i] = 0.0;
}

// p = r + beta * (p - omega * v)   (BiCGStab direction update, one fused pass)
inline void bicg_direction(const VectorXc& r, cplx beta, cplx omega, const VectorXc& v, VectorXc& p) {
  const index_t n = r.size();
  const cplx bo = cmul(beta, omega);
  const double br = beta.real(), bi = beta.imag(), cr = bo.real(), ci = bo.imag();
  const double* pr = rd(r);
  const double* pv = rd(v);
  double* pp = wr(p);
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
  for (index_t i = 0; i < n; ++i) {
    const double rr = pr[2 * i], ri = pr[2 * i + 1];
    const double vr = pv[2 * i], vi = pv[2 * i + 1];
    const double qr = pp[2 * i], qi = pp[2 * i + 1];
    pp[2 * i] = rr + (br * qr - bi * qi) - (cr * vr - ci * vi);
    pp[2 * i + 1] = ri + (br * qi + bi * qr) - (cr * vi + ci * vr);
  }
}

// out (+)= sum_{i<k} y[i] * V[i], cache-blocked so every V[i] is streamed exactly once.
inline void lincomb(const std::vector<VectorXc>& V, const VectorXc& y, int k, VectorXc& out,
                    bool accumulate) {
  const index_t n = V.empty() ? out.size() : V[0].size();
  if (out.size() != n) out.resize(n);
  constexpr index_t chunk = 2048;
  const index_t nchunks = (n + chunk - 1) / chunk;
  double* po = wr(out);
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
  for (index_t c = 0; c < nchunks; ++c) {
    const index_t lo = c * chunk, hi = std::min(n, lo + chunk);
    if (!accumulate)
      for (index_t e = 2 * lo; e < 2 * hi; ++e) po[e] = 0.0;
    for (int i = 0; i < k; ++i) {
      const double yr = y[i].real(), yi = y[i].imag();
      const double* pv = rd(V[i]);
      for (index_t e = lo; e < hi; ++e) {
        const double vr = pv[2 * e], vi = pv[2 * e + 1];
        po[2 * e] += yr * vr - yi * vi;
        po[2 * e + 1] += yr * vi + yi * vr;
      }
    }
  }
}

}  // namespace vec
}  // namespace rka::solver
