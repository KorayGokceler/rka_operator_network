#pragma once
// ILU(0): incomplete LU factorisation on the sparsity pattern of A (no fill-in), stored in
// the template scalar (cplx or cplxf); apply() = forward + backward substitution in double.
//
// EFIE-type matrices are indefinite / complex-symmetric and ILU(0) can break down or become
// unstable: pivots smaller than pivot_tol * (max |a_ij| of the row) are boosted (replaced by
// that magnitude, keeping the phase) and counted; an optional relative complex diagonal shift
// a_ii *= (1 + diag_shift) stabilises the factorisation (a purely imaginary shift of 0.05..0.3
// is typical for wave problems).
//
// Parallelism: triangular solves are inherently sequential. With num_parts > 1 the rows are cut
// into contiguous parts and couplings between different parts are DROPPED (block-Jacobi of
// ILU(0) factors, "domain decomposition"); factorisation and solves then run part-parallel.
// With MLFMA ordering (unknowns sorted by octree box) this loses little quality.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <Eigen/SparseCore>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "rka/linear_operator.hpp"
#include "rka/solver/common.hpp"
#include "rka/solver/sparse_utils.hpp"

namespace rka::solver {

struct ILU0Options {
  cplx   diag_shift = 0.0;  // a_ii <- a_ii * (1 + diag_shift) before factorisation
  double pivot_tol = 1e-8;  // relative pivot threshold (w.r.t. max |a_ij| in the row)
  int    num_parts = 1;     // >1: domain-decomposed ILU(0); 0 = number of OpenMP threads
};

template <class Scalar = cplxf>
class ILU0Preconditioner final : public Preconditioner {
  static_assert(std::is_same_v<Scalar, cplx> || std::is_same_v<Scalar, cplxf>);
  using R = typename Scalar::value_type;

  static Scalar mul(const Scalar& a, const Scalar& b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
  }
  static Scalar inv(const Scalar& a) {
    const R d = a.real() * a.real() + a.imag() * a.imag();
    return {a.real() / d, -a.imag() / d};
  }

public:
  template <class S, class I>
  explicit ILU0Preconditioner(const Eigen::SparseMatrix<S, Eigen::RowMajor, I>& A, const ILU0Options& opt = {}) {
    detail::Timer timer;
    n_ = A.rows();
    int parts = opt.num_parts;
#ifdef _OPENMP
    if (parts <= 0) parts = omp_get_max_threads();
#else
    if (parts <= 0) parts = 1;
#endif
    parts = int(std::max<index_t>(1, std::min<index_t>(parts, n_)));
    bounds_.resize(parts + 1);
    for (int q = 0; q <= parts; ++q) bounds_[q] = n_ * q / parts;

    F_ = detail::to_csr<Scalar>(A, /*sort_cols=*/true, /*add_diag=*/true, parts > 1 ? &bounds_ : nullptr);
    diag_.resize(n_);
    for (index_t i = 0; i < n_; ++i) {
      for (std::int64_t p = F_.rowptr[i]; p < F_.rowptr[i + 1]; ++p)
        if (F_.col[p] == i) { diag_[i] = p; break; }
    }
    const Scalar shift(R(1.0 + opt.diag_shift.real()), R(opt.diag_shift.imag()));
    index_t boosted = 0;
    double min_ratio = std::numeric_limits<double>::infinity();
#pragma omp parallel for schedule(static) reduction(+ : boosted) reduction(min : min_ratio) if (parts > 1)
    for (int q = 0; q < parts; ++q) {
      std::vector<std::int32_t> iw(n_ > 0 ? n_ : 1, -1);
      for (index_t i = bounds_[q]; i < bounds_[q + 1]; ++i) {
        const std::int64_t rb = F_.rowptr[i], re = F_.rowptr[i + 1];
        double rowmax = 0.0;
        for (std::int64_t p = rb; p < re; ++p) {
          rowmax = std::max(rowmax, double(std::abs(F_.val[p])));
          iw[F_.col[p]] = std::int32_t(p);
        }
        if (opt.diag_shift != cplx(0.0)) F_.val[diag_[i]] = mul(F_.val[diag_[i]], shift);
        for (std::int64_t p = rb; p < re; ++p) {
          const std::int32_t k = F_.col[p];
          if (k >= i) break;
          const Scalar lik = mul(F_.val[p], F_.val[diag_[k]]);  // diag stores 1/u_kk
          F_.val[p] = lik;
          for (std::int64_t qq = diag_[k] + 1; qq < F_.rowptr[k + 1]; ++qq) {
            const std::int32_t pos = iw[F_.col[qq]];
            if (pos >= 0) {
              const Scalar t = mul(lik, F_.val[qq]);
              F_.val[pos] -= t;
            }
          }
        }
        // pivot check / boosting
        Scalar piv = F_.val[diag_[i]];
        const double floor_abs = opt.pivot_tol * (rowmax > 0 ? rowmax : 1.0);
        const double ap = std::abs(piv);
        min_ratio = std::min(min_ratio, rowmax > 0 ? ap / rowmax : 1.0);
        if (!(ap >= floor_abs) || !std::isfinite(ap)) {
          const Scalar ph = (std::isfinite(ap) && ap > 0) ? Scalar(piv.real() / R(ap), piv.imag() / R(ap)) : Scalar(1, 0);
          piv = Scalar(ph.real() * R(floor_abs), ph.imag() * R(floor_abs));
          ++boosted;
        }
        F_.val[diag_[i]] = inv(piv);
        for (std::int64_t p = rb; p < re; ++p) iw[F_.col[p]] = -1;
      }
    }
    boosted_ = boosted;
    min_pivot_ratio_ = std::isfinite(min_ratio) ? min_ratio : 1.0;
    setup_seconds_ = timer.seconds();
  }

  index_t size() const override { return n_; }

  void apply(const VectorXc& r, VectorXc& z) const override {
    z.resize(n_);
    const int parts = int(bounds_.size()) - 1;
#pragma omp parallel for schedule(static) if (parts > 1)
    for (int q = 0; q < parts; ++q) {
      const index_t lo = bounds_[q], hi = bounds_[q + 1];
      // forward: L y = r  (unit lower)
      for (index_t i = lo; i < hi; ++i) {
        double sr = r[i].real(), si = r[i].imag();
        for (std::int64_t p = F_.rowptr[i]; p < diag_[i]; ++p) {
          const cplx zv = z[F_.col[p]];
          const double ar = double(F_.val[p].real()), ai = double(F_.val[p].imag());
          sr -= ar * zv.real() - ai * zv.imag();
          si -= ar * zv.imag() + ai * zv.real();
        }
        z[i] = cplx(sr, si);
      }
      // backward: U z = y,  diag holds 1/u_ii
      for (index_t i = hi - 1; i >= lo; --i) {
        double sr = z[i].real(), si = z[i].imag();
        for (std::int64_t p = diag_[i] + 1; p < F_.rowptr[i + 1]; ++p) {
          const cplx zv = z[F_.col[p]];
          const double ar = double(F_.val[p].real()), ai = double(F_.val[p].imag());
          sr -= ar * zv.real() - ai * zv.imag();
          si -= ar * zv.imag() + ai * zv.real();
        }
        const double dr = double(F_.val[diag_[i]].real()), di = double(F_.val[diag_[i]].imag());
        z[i] = cplx(dr * sr - di * si, dr * si + di * sr);
      }
    }
  }

  index_t num_boosted_pivots() const { return boosted_; }
  double min_pivot_ratio() const { return min_pivot_ratio_; }
  index_t nnz() const { return F_.nnz(); }
  double setup_seconds() const { return setup_seconds_; }
  std::size_t memory_bytes() const { return F_.memory_bytes() + diag_.capacity() * sizeof(std::int64_t); }

private:
  index_t n_ = 0;
  CsrMatrix<Scalar> F_;                 // L (strict lower, unit diag implied) + U, diag = 1/u_ii
  std::vector<std::int64_t> diag_;      // position of the diagonal entry of every row
  std::vector<index_t> bounds_;         // row ranges of the parts
  index_t boosted_ = 0;
  double min_pivot_ratio_ = 1.0;
  double setup_seconds_ = 0.0;
};

}  // namespace rka::solver
