#pragma once
// Preconditioner defined by an inner iterative solve with a (cheaper) operator, e.g. a coarse /
// low-accuracy MLFMA. Because the result depends on the right-hand side, use it ONLY with
// FGMRES. The inner solve starts from zero and uses its own options (typically tol 1e-1..1e-2,
// few iterations) and an optional inner preconditioner.
#include "rka/linear_operator.hpp"
#include "rka/solver/bicgstab.hpp"
#include "rka/solver/gmres.hpp"

namespace rka::solver {

class InnerSolvePreconditioner final : public Preconditioner {
public:
  enum class Kind { GMRES, BiCGStab };
  InnerSolvePreconditioner(const LinearOperator& coarse_op, const Preconditioner* inner_precond,
                           SolverOptions inner_opt, Kind kind = Kind::GMRES)
      : A_(coarse_op), M_(inner_precond), opt_(std::move(inner_opt)), kind_(kind) {
    opt_.use_initial_guess = false;
    opt_.callback = nullptr;
    opt_.verbose = 0;
  }
  index_t size() const override { return A_.size(); }
  void apply(const VectorXc& r, VectorXc& z) const override {
    z.resize(A_.size());
    z.setZero();
    const SolverResult res = (kind_ == Kind::GMRES) ? gmres(A_, r, z, opt_, M_) : bicgstab(A_, r, z, opt_, M_);
    inner_iterations_ += res.iterations;
    ++calls_;
  }
  long total_inner_iterations() const { return inner_iterations_; }
  long calls() const { return calls_; }
private:
  const LinearOperator& A_;
  const Preconditioner* M_;
  SolverOptions opt_;
  Kind kind_;
  mutable long inner_iterations_ = 0, calls_ = 0;
};

}  // namespace rka::solver
