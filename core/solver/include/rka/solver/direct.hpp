#pragma once
// Dense direct solver (partial-pivoting LU) for small MoM problems, with multi-RHS solve.
// Also usable as a (perfect) Preconditioner / for the final residual check.
#include <stdexcept>
#include <Eigen/Dense>
#include "rka/linear_operator.hpp"
#include "rka/solver/common.hpp"

namespace rka::solver {

class DenseLUSolver final : public Preconditioner {
public:
  // Factorises a copy of A.
  explicit DenseLUSolver(const MatrixXc& A) : lu_mat_(A), lu_(lu_mat_) { check(); }
  // Factorises in place, consuming A's storage (no second N^2 copy): pass std::move(A).
  explicit DenseLUSolver(MatrixXc&& A) : lu_mat_(std::move(A)), lu_(lu_mat_) { check(); }
  DenseLUSolver(const DenseLUSolver&) = delete;
  DenseLUSolver& operator=(const DenseLUSolver&) = delete;
  DenseLUSolver(DenseLUSolver&&) = delete;
  DenseLUSolver& operator=(DenseLUSolver&&) = delete;

  index_t size() const override { return lu_mat_.rows(); }

  VectorXc solve(const VectorXc& b) const { return lu_.solve(b); }
  MatrixXc solve(const MatrixXc& B) const { return lu_.solve(B); }  // multiple RHS (columns)
  void apply(const VectorXc& r, VectorXc& z) const override { z = lu_.solve(r); }

  // Convenience: solve and report ||b - A x|| / ||b|| against the ORIGINAL matrix.
  static double relative_residual(const MatrixXc& A, const VectorXc& x, const VectorXc& b) {
    const double nb = b.norm();
    return nb > 0 ? (b - A * x).norm() / nb : (A * x).norm();
  }

private:
  void check() const {
    if (lu_mat_.rows() != lu_mat_.cols()) throw std::invalid_argument("DenseLUSolver: matrix must be square");
  }
  MatrixXc lu_mat_;                                   // holds the in-place LU factors
  Eigen::PartialPivLU<Eigen::Ref<MatrixXc>> lu_;       // factorises lu_mat_ in place
};

// Convenience one-shot: x = A^{-1} b.
inline VectorXc direct_solve(const MatrixXc& A, const VectorXc& b) { return DenseLUSolver(A).solve(b); }

}  // namespace rka::solver
