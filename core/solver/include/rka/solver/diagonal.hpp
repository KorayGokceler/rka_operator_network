#pragma once
// Jacobi (diagonal) preconditioner: z = D^{-1} r.
#include <Eigen/SparseCore>
#include "rka/linear_operator.hpp"
#include "rka/solver/operators.hpp"

namespace rka::solver {

class DiagonalPreconditioner final : public Preconditioner {
public:
  // From an explicit diagonal. Zero entries are replaced by 1 (identity on that row).
  explicit DiagonalPreconditioner(const VectorXc& diag) { init(diag); }

  // From a sparse matrix of any stored scalar (only the diagonal is read).
  template <class S, class I>
  explicit DiagonalPreconditioner(const Eigen::SparseMatrix<S, Eigen::RowMajor, I>& A) {
    VectorXc d = VectorXc::Zero(A.rows());
    using SpM = Eigen::SparseMatrix<S, Eigen::RowMajor, I>;
    for (index_t i = 0; i < A.rows(); ++i)
      for (typename SpM::InnerIterator it(A, i); it; ++it)
        if (it.col() == i) d[i] = detail::to_cplx(it.value());
    init(d);
  }

  // From a dense matrix.
  explicit DiagonalPreconditioner(const MatrixXc& A) { init(VectorXc(A.diagonal())); }

  index_t size() const override { return inv_.size(); }
  void apply(const VectorXc& r, VectorXc& z) const override {
    z.resize(inv_.size());
    const index_t n = inv_.size();
#pragma omp parallel for schedule(static) if (n >= kParallelThreshold)
    for (index_t i = 0; i < n; ++i) z[i] = cmul(inv_[i], r[i]);
  }
  index_t num_zero_diagonal() const { return zeros_; }
  std::size_t memory_bytes() const { return std::size_t(inv_.size()) * sizeof(cplx); }

private:
  void init(const VectorXc& d) {
    inv_.resize(d.size());
    zeros_ = 0;
    for (index_t i = 0; i < d.size(); ++i) {
      if (std::abs(d[i]) == 0.0) { inv_[i] = 1.0; ++zeros_; }
      else inv_[i] = 1.0 / d[i];
    }
  }
  VectorXc inv_;
  index_t zeros_ = 0;
};

}  // namespace rka::solver
