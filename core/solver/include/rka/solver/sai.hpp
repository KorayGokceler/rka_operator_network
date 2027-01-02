#pragma once
// SAI: sparse approximate inverse by Frobenius-norm minimisation
//        min_M ||I - M A~||_F      (A~ = optionally sparsified near-field matrix)
// which decouples into one small dense least-squares problem per ROW k of M:
//        min_m || A~(J,I)^T m - e_k ||_2 ,   J = pattern of row k of M,  I = union of the
//        column patterns of rows J of A~  (so the LS matrix is |I| x |J|, solved with QR).
// Applying the preconditioner is a single (OpenMP-parallel) sparse matrix-vector product,
// so unlike ILU it scales perfectly with threads: the method of choice for large MLFMA
// problems. The factor M is stored in the template scalar (cplx / cplxf); the small LS
// problems are always solved in double precision.
//
// Memory/cost control: sparsify A~ with drop_tol / matrix_max_nnz (rows used in the LS
// problems) and pattern_max_nnz (pattern of M). The cost per row is O(|I| |J|^2).
#include <algorithm>
#include <cmath>
#include <limits>
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include "rka/linear_operator.hpp"
#include "rka/solver/block_vec.hpp"
#include "rka/solver/common.hpp"
#include "rka/solver/sparse_utils.hpp"

namespace rka::solver {

struct SAIOptions {
  double drop_tol = 0.0;       // drop a_ij with |a_ij| < drop_tol * max_j |a_ij| (diagonal kept)
  int matrix_max_nnz = 0;      // keep at most this many largest entries per row of A~ (0 = all)
  int pattern_max_nnz = 0;     // at most this many entries per row of M (0 = pattern of A~ row)
  // > 0: the two limits follow the local density of A (finely meshed regions of an EFIE matrix need a longer pattern). Row i of M
  // keeps p_i = clamp(adaptive_fill * nnz(A_i), pattern_max_nnz, adaptive_max) entries, row i of A~ 2 p_i. Rows where p_i is
  // pattern_max_nnz keep exactly the two limits above.  Needs both limits.
  double adaptive_fill = 0.0;
  int adaptive_max = 90;
  double rcond_tol = 1e-10;    // |R_min|/|R_max| below which a rank-revealing solve is used
};

template <class Scalar = cplxf>
class SAIPreconditioner final : public Preconditioner {
  static_assert(std::is_same_v<Scalar, cplx> || std::is_same_v<Scalar, cplxf>);

public:
  template <class S, class I>
  explicit SAIPreconditioner(const Eigen::SparseMatrix<S, Eigen::RowMajor, I>& A, const SAIOptions& opt = {}) {
    detail::Timer timer;
    if (A.rows() != A.cols()) throw std::invalid_argument("SAI: matrix must be square");
    n_ = A.rows();
    plim_.clear();
    if (opt.adaptive_fill > 0.0) {
      if (opt.pattern_max_nnz <= 0 || opt.matrix_max_nnz <= 0)
        throw std::invalid_argument("SAI: adaptive_fill needs pattern_max_nnz and matrix_max_nnz");
      plim_.resize(static_cast<std::size_t>(n_));
      const auto* inner = A.innerNonZeroPtr();
      for (index_t i = 0; i < n_; ++i) {
        const double nnz = inner ? double(inner[i]) : double(A.outerIndexPtr()[i + 1] - A.outerIndexPtr()[i]);
        plim_[static_cast<std::size_t>(i)] =
            std::max(opt.pattern_max_nnz, int(std::min(double(opt.adaptive_max), std::ceil(opt.adaptive_fill * nnz))));
      }
    }
    const bool sparsify = opt.drop_tol > 0.0 || opt.matrix_max_nnz > 0;
    if (!sparsify && A.isCompressed()) {
      build<S, I, I>(A.outerIndexPtr(), A.innerIndexPtr(), A.valuePtr(), opt);
    } else if (!sparsify) {
      CsrMatrix<S> C = detail::to_csr<S>(A, false, false);
      build<S, std::int64_t, std::int32_t>(C.rowptr.data(), C.col.data(), C.val.data(), opt);
    } else {
      CsrMatrix<S> C = detail::to_csr<S>(A, false, false);
      CsrMatrix<S> T = sparsify_rows<S>(C, opt);
      std::vector<std::int64_t>().swap(C.rowptr);
      std::vector<std::int32_t>().swap(C.col);
      std::vector<S>().swap(C.val);
      build<S, std::int64_t, std::int32_t>(T.rowptr.data(), T.col.data(), T.val.data(), opt);
    }
    std::vector<int>().swap(plim_);
    setup_seconds_ = timer.seconds();
  }

  index_t size() const override { return n_; }
  void apply(const VectorXc& r, VectorXc& z) const override { M_.spmv(r, z); }
  bool has_block() const override { return std::is_same_v<Scalar, cplxf>; }
  void apply_block(const float* r, float* z) const override {
    if constexpr (std::is_same_v<Scalar, cplxf>) detail::csr_spmm(n_, M_.rowptr.data(), M_.col.data(), M_.val.data(), r, z);
    else Preconditioner::apply_block(r, z);
  }

  index_t nnz() const { return M_.nnz(); }
  double nnz_per_row() const { return n_ ? double(M_.nnz()) / double(n_) : 0.0; }
  std::size_t memory_bytes() const { return M_.memory_bytes(); }
  double setup_seconds() const { return setup_seconds_; }
  index_t num_rank_deficient() const { return rank_deficient_; }
  const CsrMatrix<Scalar>& matrix() const { return M_; }

private:
  int pattern_limit(index_t i, const SAIOptions& opt) const { return plim_.empty() ? opt.pattern_max_nnz : plim_[static_cast<std::size_t>(i)]; }
  int matrix_limit(index_t i, const SAIOptions& opt) const {
    const int p = pattern_limit(i, opt);
    return p <= opt.pattern_max_nnz ? opt.matrix_max_nnz : std::max(opt.matrix_max_nnz, 2 * p);
  }

  // Positions (into the row's arrays) of the entries kept by threshold + count limit. The
  // diagonal entry (if stored) is always kept; `maxnnz` counts it.
  template <class Sv, class IO, class IC>
  static void select_positions(const IC* col, const Sv* val, IO b, IO e, index_t diag, double drop_tol,
                               int maxnnz, std::vector<std::int64_t>& out,
                               std::vector<std::pair<double, std::int64_t>>& scratch) {
    out.clear();
    scratch.clear();
    double amax = 0.0;
    for (IO p = b; p < e; ++p) amax = std::max(amax, double(std::abs(val[p])));
    std::int64_t dpos = -1;
    for (IO p = b; p < e; ++p) {
      if (index_t(col[p]) == diag) { dpos = p; continue; }
      const double a = std::abs(val[p]);
      if (a >= drop_tol * amax) scratch.emplace_back(a, std::int64_t(p));
    }
    const std::size_t limit = maxnnz > 0 ? std::size_t(std::max(0, maxnnz - 1)) : scratch.size();
    if (scratch.size() > limit) {
      std::nth_element(scratch.begin(), scratch.begin() + limit, scratch.end(),
                       [](const auto& x, const auto& y) { return x.first > y.first; });
      scratch.resize(limit);
    }
    for (auto& s : scratch) out.push_back(s.second);
    if (dpos >= 0) out.push_back(dpos);
    std::sort(out.begin(), out.end());
  }

  template <class S>
  CsrMatrix<S> sparsify_rows(const CsrMatrix<S>& C, const SAIOptions& opt) const {
    CsrMatrix<S> T;
    T.n = C.n;
    T.rowptr.assign(C.n + 1, 0);
#pragma omp parallel
    {
      std::vector<std::int64_t> sel;
      std::vector<std::pair<double, std::int64_t>> scr;
#pragma omp for schedule(static)
      for (index_t i = 0; i < C.n; ++i) {
        select_positions(C.col.data(), C.val.data(), C.rowptr[i], C.rowptr[i + 1], i, opt.drop_tol,
                         matrix_limit(i, opt), sel, scr);
        T.rowptr[i + 1] = std::int64_t(sel.size());
      }
    }
    for (index_t i = 0; i < C.n; ++i) T.rowptr[i + 1] += T.rowptr[i];
    T.col.resize(T.rowptr[C.n]);
    T.val.resize(T.rowptr[C.n]);
#pragma omp parallel
    {
      std::vector<std::int64_t> sel;
      std::vector<std::pair<double, std::int64_t>> scr;
#pragma omp for schedule(static)
      for (index_t i = 0; i < C.n; ++i) {
        select_positions(C.col.data(), C.val.data(), C.rowptr[i], C.rowptr[i + 1], i, opt.drop_tol,
                         matrix_limit(i, opt), sel, scr);
        std::int64_t q = T.rowptr[i];
        for (auto p : sel) { T.col[q] = C.col[p]; T.val[q] = C.val[p]; ++q; }
      }
    }
    return T;
  }

  // Core: (rp, col, val) describe A~ (row-major CSR).
  template <class Sv, class IO, class IC>
  void build(const IO* rp, const IC* col, const Sv* val, const SAIOptions& opt) {
    M_.n = n_;
    M_.rowptr.assign(n_ + 1, 0);
    // pass 1: pattern sizes
#pragma omp parallel
    {
      std::vector<std::int64_t> sel;
      std::vector<std::pair<double, std::int64_t>> scr;
#pragma omp for schedule(static)
      for (index_t k = 0; k < n_; ++k) {
        select_positions(col, val, rp[k], rp[k + 1], k, 0.0, pattern_limit(k, opt), sel, scr);
        bool has_diag = false;
        for (auto p : sel) if (index_t(col[p]) == k) { has_diag = true; break; }
        M_.rowptr[k + 1] = std::int64_t(sel.size()) + (has_diag ? 0 : 1);
      }
    }
    for (index_t k = 0; k < n_; ++k) M_.rowptr[k + 1] += M_.rowptr[k];
    M_.col.resize(M_.rowptr[n_]);
    M_.val.resize(M_.rowptr[n_]);

    index_t deficient = 0;
    // pass 2: one small least-squares problem per row
#pragma omp parallel reduction(+ : deficient)
    {
      std::vector<std::int64_t> sel;
      std::vector<std::pair<double, std::int64_t>> scr;
      std::vector<std::int32_t> mark(n_, -1);
      std::vector<std::int32_t> I, J;
      MatrixXc B, G;
      Eigen::LLT<MatrixXc> llt;
      VectorXc e, m;
#pragma omp for schedule(dynamic, 32)
      for (index_t k = 0; k < n_; ++k) {
        select_positions(col, val, rp[k], rp[k + 1], k, 0.0, pattern_limit(k, opt), sel, scr);
        J.clear();
        J.push_back(std::int32_t(k));
        for (auto p : sel) if (index_t(col[p]) != k) J.push_back(std::int32_t(col[p]));
        // row index set I (k first -> right-hand side is e_0)
        I.clear();
        I.push_back(std::int32_t(k));
        mark[k] = 0;
        for (auto j : J)
          for (IO p = rp[j]; p < rp[j + 1]; ++p) {
            const IC c = col[p];
            if (mark[c] < 0) { mark[c] = std::int32_t(I.size()); I.push_back(std::int32_t(c)); }
          }
        const index_t ni = I.size(), nj = J.size();
        B.setZero(ni, nj);
        for (index_t r = 0; r < nj; ++r) {
          const index_t j = J[r];
          for (IO p = rp[j]; p < rp[j + 1]; ++p) B(mark[col[p]], r) = detail::to_cplx(val[p]);
        }
        for (auto c : I) mark[c] = -1;
        e.setZero(ni);
        e[0] = 1.0;
        bool use_rr = ni < nj;
        bool solved = false;
        if (!use_rr) {   // normal equations (about 3x cheaper than QR) for the well conditioned rows
          G.noalias() = B.adjoint() * B;
          llt.compute(G);
          if (llt.info() == Eigen::Success) {
            double lmin = std::numeric_limits<double>::infinity(), lmax = 0.0;
            for (index_t d = 0; d < nj; ++d) {
              const double a = std::abs(llt.matrixLLT()(d, d));
              lmin = std::min(lmin, a);
              lmax = std::max(lmax, a);
            }
            if (lmin > 1e-4 * lmax) {
              m = llt.solve(B.row(0).adjoint());
              solved = true;
            }
          }
        }
        if (!use_rr && !solved) {
          Eigen::HouseholderQR<MatrixXc> qr(B);
          const auto& R = qr.matrixQR();
          double dmin = std::numeric_limits<double>::infinity(), dmax = 0.0;
          for (index_t d = 0; d < nj; ++d) {
            const double a = std::abs(R(d, d));
            dmin = std::min(dmin, a);
            dmax = std::max(dmax, a);
          }
          if (dmax > 0 && dmin > opt.rcond_tol * dmax) m = qr.solve(e);
          else use_rr = true;
        }
        if (use_rr) {
          ++deficient;
          Eigen::CompleteOrthogonalDecomposition<MatrixXc> cod(B);
          cod.setThreshold(opt.rcond_tol);
          m = cod.solve(e);
        }
        std::int64_t q = M_.rowptr[k];
        for (index_t r = 0; r < nj; ++r) {
          M_.col[q] = J[r];
          M_.val[q] = detail::from_cplx<Scalar>(m[r]);
          ++q;
        }
      }
    }
    rank_deficient_ = deficient;
  }

  index_t n_ = 0;
  CsrMatrix<Scalar> M_;
  std::vector<int> plim_;  // pattern limit of every row during the setup (adaptive_fill), empty afterwards
  index_t rank_deficient_ = 0;
  double setup_seconds_ = 0.0;
};

}  // namespace rka::solver
