#pragma once
// Abstract operator interfaces shared by MoM (dense), MLFMA (fast) and the iterative solvers.
#include <stdexcept>
#include "rka/types.hpp"

namespace rka {

// Block vectors: kLanes complex vectors stored together, single precision, 64-byte aligned:
//   x[16 n + r] = Re x_r[n],  x[16 n + 8 + r] = Im x_r[n]   (n = unknown, r = 0..7 = vector / excitation).
// One SIMD register holds the same quantity of all 8 vectors, so an operator evaluates its kernels once for 8 vectors.
inline constexpr int kLanes = 8;

// y = A x  for a square complex system of size N.
class LinearOperator {
public:
  LinearOperator() = default;
  LinearOperator(const LinearOperator&) = default;
  LinearOperator& operator=(const LinearOperator&) = default;
  LinearOperator(LinearOperator&&) = default;
  LinearOperator& operator=(LinearOperator&&) = default;
  virtual ~LinearOperator() = default;
  virtual index_t size() const = 0;
  // Must not alias: x and y are distinct vectors. y is resized by the caller to size().
  virtual void apply(const VectorXc& x, VectorXc& y) const = 0;
  // Optional: the same product for kLanes vectors at once (layout above; x and y do not overlap).
  virtual bool has_block() const { return false; }
  virtual void apply_block(const float*, float*) const { throw std::logic_error("apply_block: not supported by this operator"); }
};

// z = M^{-1} r   (right or left preconditioning is chosen by the solver).
class Preconditioner {
public:
  Preconditioner() = default;
  Preconditioner(const Preconditioner&) = default;
  Preconditioner& operator=(const Preconditioner&) = default;
  Preconditioner(Preconditioner&&) = default;
  Preconditioner& operator=(Preconditioner&&) = default;
  virtual ~Preconditioner() = default;
  virtual index_t size() const = 0;
  virtual void apply(const VectorXc& r, VectorXc& z) const = 0;
  virtual bool has_block() const { return false; }
  virtual void apply_block(const float*, float*) const { throw std::logic_error("apply_block: not supported by this preconditioner"); }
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
