#pragma once
// Abstract operator interfaces shared by MoM (dense), MLFMA (fast) and the iterative solvers.
#include "rka/types.hpp"

namespace rka {

// y = A x  for a square complex system of size N.
class LinearOperator {
public:
  virtual ~LinearOperator() = default;
  virtual index_t size() const = 0;
  // Must not alias: x and y are distinct vectors. y is resized by the caller to size().
  virtual void apply(const VectorXc& x, VectorXc& y) const = 0;
};

// z = M^{-1} r   (right or left preconditioning is chosen by the solver).
class Preconditioner {
public:
  virtual ~Preconditioner() = default;
  virtual index_t size() const = 0;
  virtual void apply(const VectorXc& r, VectorXc& z) const = 0;
};

// Identity preconditioner.
class IdentityPreconditioner final : public Preconditioner {
public:
  explicit IdentityPreconditioner(index_t n) : n_(n) {}
  index_t size() const override { return n_; }
  void apply(const VectorXc& r, VectorXc& z) const override { z = r; }
private:
  index_t n_;
};

// Wraps a dense matrix as a LinearOperator (used for MoM and for testing).
class DenseOperator final : public LinearOperator {
public:
  explicit DenseOperator(const MatrixXc& A) : A_(A) {}
  index_t size() const override { return A_.rows(); }
  void apply(const VectorXc& x, VectorXc& y) const override { y.noalias() = A_ * x; }
private:
  const MatrixXc& A_;
};

}  // namespace rka
