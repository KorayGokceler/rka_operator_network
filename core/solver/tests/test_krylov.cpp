#include <gtest/gtest.h>
#include <atomic>
#include "test_utils.hpp"

using namespace rka;
using namespace rka::solver;
using namespace rka::test;

namespace {

double true_relres(const LinearOperator& A, const VectorXc& b, const VectorXc& x) {
  VectorXc y(b.size());
  A.apply(x, y);
  return (b - y).norm() / b.norm();
}

SolverOptions tight(double tol = 1e-10, int restart = 50, int max_iter = 2000) {
  SolverOptions o;
  o.tol = tol;
  o.restart = restart;
  o.max_iter = max_iter;
  return o;
}

enum class Alg { GMRES, FGMRES, BICGSTAB };
SolverResult run(Alg a, const LinearOperator& A, const VectorXc& b, VectorXc& x, const SolverOptions& o,
                 const Preconditioner* M = nullptr) {
  switch (a) {
    case Alg::GMRES: return gmres(A, b, x, o, M);
    case Alg::FGMRES: return fgmres(A, b, x, o, M);
    default: return bicgstab(A, b, x, o, M);
  }
}
const Alg kAlgs[] = {Alg::GMRES, Alg::FGMRES, Alg::BICGSTAB};

}  // namespace

TEST(Vec, KernelsMatchEigenAboveParallelThreshold) {
  const index_t n = 3 * kParallelThreshold + 17;
  VectorXc a = random_vec(n, 1), b = random_vec(n, 2);
  EXPECT_NEAR(std::abs(vec::dot(a, b) - a.dot(b)), 0.0, 1e-8 * std::abs(a.dot(b)) + 1e-8);
  EXPECT_NEAR(vec::norm(a), a.norm(), 1e-10 * a.norm());
  VectorXc y = b;
  vec::axpy(cplx(0.3, -0.7), a, y);
  EXPECT_LT((y - (b + cplx(0.3, -0.7) * a)).norm(), 1e-10 * y.norm());
  std::vector<VectorXc> V{a, b, y};
  VectorXc c(3);
  c << cplx(1, 2), cplx(-0.5, 0.1), cplx(0, 3);
  VectorXc out(n), ref = c[0] * a + c[1] * b + c[2] * y;
  vec::lincomb(V, c, 3, out, false);
  EXPECT_LT((out - ref).norm(), 1e-10 * ref.norm());
  vec::lincomb(V, c, 3, out, true);
  EXPECT_LT((out - 2.0 * ref).norm(), 1e-10 * ref.norm());
  VectorXc d(n);
  vec::sub(a, b, d);
  EXPECT_LT((d - (a - b)).norm(), 1e-12);
}

TEST(Krylov, DiagonallyDominantDenseAllSolversMatchDirect) {
  const index_t n = 200;
  MatrixXc A = diag_dominant(n, 1.2);
  VectorXc b = random_vec(n, 11);
  VectorXc xref = DenseLUSolver(A).solve(b);
  DenseOperator op(A);
  for (Alg a : kAlgs) {
    VectorXc x;
    auto r = run(a, op, b, x, tight(1e-12));
    EXPECT_TRUE(r.converged) << int(a);
    EXPECT_LT((x - xref).norm() / xref.norm(), 1e-9) << int(a);
    EXPECT_LT(true_relres(op, b, x), 1e-11);
    EXPECT_LT(r.final_rel_residual, 1e-12);
  }
}

TEST(Krylov, ComplexSymmetricDense) {
  const index_t n = 300;
  MatrixXc A = complex_symmetric(n);
  ASSERT_LT((A - A.transpose()).norm(), 1e-12);
  ASSERT_GT((A - A.adjoint()).norm(), 1.0);  // not Hermitian
  VectorXc b = random_vec(n, 5);
  VectorXc xref = DenseLUSolver(A).solve(b);
  DenseOperator op(A);
  for (Alg a : kAlgs) {
    VectorXc x;
    auto r = run(a, op, b, x, tight(1e-11));
    EXPECT_TRUE(r.converged) << int(a);
    EXPECT_LT((x - xref).norm() / xref.norm(), 1e-8) << int(a);
  }
}

TEST(Krylov, SparseHelmholtz2DMatchesSparseLU) {
  SpMat A = helmholtz2d(70, 70, 0.4, 0.1);
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 21);
  VectorXc xref = sparse_direct(A, b);
  ILU0Preconditioner<cplx> ilu(A);
  for (Alg a : kAlgs) {
    VectorXc x;
    auto r = run(a, op, b, x, tight(1e-9, 50, 3000), &ilu);
    EXPECT_TRUE(r.converged) << int(a);
    EXPECT_LT((x - xref).norm() / xref.norm(), 1e-6) << int(a);
  }
}

TEST(Krylov, SparseHelmholtz3DMatchesSparseLU) {
  SpMat A = helmholtz3d(20, 20, 20, 0.5, 0.1);
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 22);
  VectorXc xref = sparse_direct(A, b);
  ILU0Preconditioner<cplx> ilu(A);
  for (Alg a : kAlgs) {
    VectorXc x;
    auto r = run(a, op, b, x, tight(1e-9, 50, 3000), &ilu);
    EXPECT_TRUE(r.converged) << int(a);
    EXPECT_LT((x - xref).norm() / xref.norm(), 1e-6) << int(a);
  }
}

TEST(Krylov, ZeroRhsAndAlreadyConverged) {
  MatrixXc A = diag_dominant(50);
  DenseOperator op(A);
  VectorXc b = VectorXc::Zero(50), x = random_vec(50);
  for (Alg a : kAlgs) {
    VectorXc xx = x;
    auto r = run(a, op, b, xx, tight());
    EXPECT_TRUE(r.converged);
    EXPECT_EQ(r.iterations, 0);
    EXPECT_EQ(xx.norm(), 0.0);
  }
  // exact solution as initial guess -> zero iterations
  VectorXc b2 = random_vec(50, 9), xe = DenseLUSolver(A).solve(b2);
  for (Alg a : kAlgs) {
    VectorXc xx = xe;
    auto r = run(a, op, b2, xx, tight(1e-8));
    EXPECT_TRUE(r.converged);
    EXPECT_EQ(r.iterations, 0);
  }
}

TEST(Krylov, RestartBehaviour) {
  SpMat A = helmholtz2d(40, 40, 0.4, 0.15);
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 31);
  VectorXc xref = sparse_direct(A, b);
  int its_small = 0, its_large = 0;
  for (int m : {10, 30, 200}) {
    VectorXc x;
    SolverOptions o = tight(1e-8, m, 20000);
    auto r = gmres(op, b, x, o);
    EXPECT_TRUE(r.converged) << "m=" << m;
    EXPECT_LT((x - xref).norm() / xref.norm(), 1e-5);
    if (m == 10) its_small = r.iterations;
    if (m == 200) its_large = r.iterations;
    // matvecs = iterations + one true-residual per cycle (+ initial none since x0 = 0)
    EXPECT_GE(r.matvecs, r.iterations);
    EXPECT_EQ(r.residual_history.size(), size_t(r.iterations));
  }
  EXPECT_GT(its_small, its_large);  // restarting costs iterations
  // restart larger than max_iter / N is clamped gracefully
  VectorXc x;
  SolverOptions o = tight(1e-8, 1000000, 5);
  auto r = gmres(op, b, x, o);
  EXPECT_LE(r.iterations, 5);
  EXPECT_FALSE(r.converged);
}

TEST(Krylov, FullGmresTerminatesInNStepsOnSmallSystem) {
  const index_t n = 40;
  MatrixXc A = random_dense(n, 77) + 3.0 * MatrixXc::Identity(n, n);
  DenseOperator op(A);
  VectorXc b = random_vec(n, 8), x;
  auto r = gmres(op, b, x, tight(1e-10, 100, 100));
  EXPECT_TRUE(r.converged);
  EXPECT_LE(r.iterations, n + 1);
}

TEST(Krylov, InitialGuessReducesIterations) {
  SpMat A = helmholtz2d(50, 50, 0.4, 0.1);
  SparseOperator<cplx> op(A);
  ILU0Preconditioner<cplx> ilu(A);
  VectorXc b = random_vec(A.rows(), 41);
  VectorXc xref = sparse_direct(A, b);
  for (Alg a : kAlgs) {
    VectorXc x0;
    auto cold = run(a, op, b, x0, tight(1e-8), &ilu);
    // "previous angle" guess: solution of a slightly different rhs
    VectorXc b2 = b + 0.05 * random_vec(b.size(), 42) * b.norm() / std::sqrt(double(b.size()));
    VectorXc xg = sparse_direct(A, b2);
    VectorXc x1 = xg;
    auto warm = run(a, op, b, x1, tight(1e-8), &ilu);
    EXPECT_TRUE(cold.converged && warm.converged) << int(a);
    EXPECT_LT(warm.iterations, cold.iterations) << int(a);
    EXPECT_LT((x1 - xref).norm() / xref.norm(), 1e-5);
    // use_initial_guess = false ignores x
    VectorXc x2 = xg;
    SolverOptions o = tight(1e-8);
    o.use_initial_guess = false;
    auto ign = run(a, op, b, x2, o, &ilu);
    EXPECT_EQ(ign.iterations, cold.iterations) << int(a);
  }
}

TEST(Krylov, CancellationViaCallbackAndStopFlag) {
  SpMat A = helmholtz2d(80, 80, 0.4, 0.05);
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 51);
  for (Alg a : kAlgs) {
    VectorXc x;
    SolverOptions o = tight(1e-12, 50, 5000);
    int calls = 0, last_it = 0;
    o.callback = [&](int it, double rel) {
      ++calls;
      last_it = it;
      EXPECT_GT(rel, 0.0);
      return it < 7;
    };
    auto r = run(a, op, b, x, o);
    EXPECT_TRUE(r.cancelled) << int(a);
    EXPECT_FALSE(r.converged);
    EXPECT_EQ(r.iterations, 7);
    EXPECT_EQ(last_it, 7);
    EXPECT_EQ(calls, 7);
    EXPECT_GT(x.norm(), 0.0);  // partial solution is returned

    std::atomic<bool> stop{true};
    VectorXc x2;
    SolverOptions o2 = tight(1e-12, 50, 5000);
    o2.stop_flag = &stop;
    auto r2 = run(a, op, b, x2, o2);
    EXPECT_TRUE(r2.cancelled) << int(a);
    EXPECT_LE(r2.iterations, 1);
  }
}

TEST(Krylov, ResidualHistoryMonotoneForGmres) {
  SpMat A = helmholtz2d(50, 50, 0.4, 0.05);
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 61);
  for (int m : {20, 500}) {
    for (bool flex : {false, true}) {
      VectorXc x;
      SolverOptions o = tight(1e-7, m, 4000);
      auto r = flex ? fgmres(op, b, x, o) : gmres(op, b, x, o);
      EXPECT_TRUE(r.converged);
      ASSERT_GT(r.residual_history.size(), 5u);
      for (size_t i = 1; i < r.residual_history.size(); ++i)
        EXPECT_LE(r.residual_history[i], r.residual_history[i - 1] * (1 + 1e-8)) << "i=" << i << " m=" << m;
      EXPECT_LE(r.residual_history.back(), 1e-7);
    }
  }
}

TEST(Krylov, ReorthogonalizationAndCountingOperator) {
  MatrixXc A = complex_symmetric(150);
  DenseOperator dop(A);
  CountingOperator op(dop);
  VectorXc b = random_vec(150, 3), x;
  SolverOptions o = tight(1e-12, 60, 500);
  o.reorthogonalize = true;
  auto r = gmres(op, b, x, o);
  EXPECT_TRUE(r.converged);
  EXPECT_EQ(op.count(), r.matvecs);
  EXPECT_LT(true_relres(dop, b, x), 1e-11);
  op.reset();
  VectorXc x2 = x;  // exact-ish initial guess: needs 1 matvec for the initial residual
  o.tol = 1e-6;
  auto r2 = gmres(op, b, x2, o);
  EXPECT_EQ(r2.iterations, 0);
  EXPECT_EQ(op.count(), 1);
  EXPECT_EQ(r2.matvecs, 1);
}

TEST(Krylov, FgmresWithVariablePreconditionerInnerSolve) {
  // Preconditioner = inner GMRES (loose tolerance) on a perturbed "coarse" operator:
  // the preconditioner varies with every call, FGMRES must still converge.
  SpMat A = helmholtz2d(80, 80, 0.4, 0.1);
  SpMat Ac = helmholtz2d(80, 80, 0.4, 0.2);  // "coarse" model with more damping
  SparseOperator<cplx> op(A), opc(Ac);
  ILU0Preconditioner<cplx> ilu_c(Ac);
  VectorXc b = random_vec(A.rows(), 71), xref = sparse_direct(A, b);
  SolverOptions inner;
  inner.tol = 0.1;
  inner.restart = 20;
  inner.max_iter = 20;
  InnerSolvePreconditioner pre(opc, &ilu_c, inner);
  VectorXc x;
  SolverOptions o = tight(1e-8, 50, 500);
  auto r = fgmres(op, b, x, o, &pre);
  EXPECT_TRUE(r.converged);
  EXPECT_LT((x - xref).norm() / xref.norm(), 1e-5);
  EXPECT_GT(pre.calls(), 0);
  VectorXc x0;
  auto r0 = fgmres(op, b, x0, o);
  EXPECT_LT(r.iterations, r0.iterations);
}

TEST(Krylov, FgmresEqualsGmresForFixedPreconditioner) {
  SpMat A = helmholtz2d(60, 60, 0.4, 0.1);
  SparseOperator<cplx> op(A);
  ILU0Preconditioner<cplx> ilu(A);
  VectorXc b = random_vec(A.rows(), 81), x1, x2;
  auto g = gmres(op, b, x1, tight(1e-9), &ilu);
  auto f = fgmres(op, b, x2, tight(1e-9), &ilu);
  EXPECT_EQ(g.iterations, f.iterations);
  EXPECT_LT((x1 - x2).norm() / x1.norm(), 1e-8);
}

TEST(Krylov, SolverFactoryAndStringParsing) {
  MatrixXc A = diag_dominant(30);
  DenseOperator op(A);
  VectorXc b = random_vec(30, 4);
  for (const char* s : {"gmres", "FGMRES", "bicgstab"}) {
    VectorXc x;
    auto r = solve(parse_solver_type(s), op, b, x, tight(1e-10));
    EXPECT_TRUE(r.converged) << s;
  }
  EXPECT_THROW(parse_solver_type("bogus"), std::invalid_argument);
  EXPECT_EQ(parse_precond_type("block_jacobi"), PrecondType::BlockJacobi);
}

// ---- block GMRES (8 right-hand sides per SIMD block)
namespace {
class BlockDense final : public LinearOperator {  // dense operator with apply_block
public:
  explicit BlockDense(MatrixXc A) : A_(std::move(A)) {}
  index_t size() const override { return A_.rows(); }
  void apply(const VectorXc& x, VectorXc& y) const override { y = A_ * x; }
  bool has_block() const override { return true; }
  void apply_block(const float* x, float* y) const override {
    const index_t n = size();
    MatrixXc X(n, 8);
    for (index_t i = 0; i < n; ++i)
      for (int r = 0; r < 8; ++r) X(i, r) = cplx(x[16 * i + r], x[16 * i + 8 + r]);
    const MatrixXc Y = A_ * X;
    for (index_t i = 0; i < n; ++i)
      for (int r = 0; r < 8; ++r) { y[16 * i + r] = float(Y(i, r).real()); y[16 * i + 8 + r] = float(Y(i, r).imag()); }
  }
private:
  MatrixXc A_;
};
}  // namespace

TEST(BlockGmres, MatchesDirectForAnyNumberOfRhs) {
  const index_t n = 700;
  const MatrixXc A = test::complex_symmetric(n);
  const BlockDense op(A);
  const Eigen::PartialPivLU<MatrixXc> lu(A);
  for (int nb : {1, 5, 8, 13, 16}) {
    MatrixXc B(n, nb), X;
    for (int c = 0; c < nb; ++c) B.col(c) = (1.0 + c) * test::random_vec(n, 50u + static_cast<unsigned>(c));
    if (nb == 5) B.col(2).setZero();
    solver::SolverOptions o;
    o.tol = 1e-4;
    o.restart = nb == 13 ? 4 : 50;      // 13: restarted cycles
    const auto r = solver::block_gmres(op, B, X, o);
    for (int c = 0; c < nb; ++c) {
      EXPECT_TRUE(r.converged[static_cast<std::size_t>(c)]) << nb << " " << c;
      const double bn = B.col(c).norm();
      if (bn == 0) { EXPECT_EQ(X.col(c).norm(), 0.0); continue; }
      EXPECT_LT((B.col(c) - A * X.col(c)).norm() / bn, 1.1e-4) << nb << " " << c;
      EXPECT_LT((X.col(c) - lu.solve(B.col(c))).norm() / X.col(c).norm(), 1e-3);
    }
  }
}

TEST(BlockGmres, SaiPreconditionedAndDependentRhs) {
  const test::SpMat H = test::helmholtz2d(60, 50, 0.6, 0.3);
  const index_t n = H.rows();
  const test::SpMatF Hf = H.cast<cplxf>();
  const solver::SAIPreconditioner<cplxf> M(Hf);
  ASSERT_TRUE(M.has_block());
  // block product of the preconditioner = 8 single products
  solver::AlignedBuf x(static_cast<std::size_t>(16 * n)), y(static_cast<std::size_t>(16 * n));
  MatrixXc V(n, 8);
  for (int r = 0; r < 8; ++r) V.col(r) = test::random_vec(n, 90u + static_cast<unsigned>(r));
  for (index_t i = 0; i < n; ++i)
    for (int r = 0; r < 8; ++r) { x.data()[16 * i + r] = float(V(i, r).real()); x.data()[16 * i + 8 + r] = float(V(i, r).imag()); }
  M.apply_block(x.data(), y.data());
  for (int r = 0; r < 8; ++r) {
    VectorXc z;
    M.apply(V.col(r), z);
    double e = 0;
    for (index_t i = 0; i < n; ++i) e += std::norm(z[i] - cplx(y.data()[16 * i + r], y.data()[16 * i + 8 + r]));
    EXPECT_LT(std::sqrt(e) / z.norm(), 1e-5);
  }
  const BlockDense op{MatrixXc(H)};
  MatrixXc X;
  solver::SolverOptions o;
  o.tol = 1e-3;
  o.max_iter = 200;
  auto r = solver::block_gmres(op, V, X, o, &M);
  for (int c = 0; c < 8; ++c) EXPECT_TRUE(r.converged[static_cast<std::size_t>(c)]);
  // two identical right-hand sides: no NaN, no false claim (the caller falls back to gmres)
  V.col(3) = V.col(0);
  r = solver::block_gmres(op, V, X, o, &M);
  EXPECT_TRUE(X.allFinite());
  for (int c = 0; c < 8; ++c) {
    const double t = (V.col(c) - H * X.col(c)).norm() / V.col(c).norm();
    EXPECT_NEAR(t, r.final_rel_residual[static_cast<std::size_t>(c)], 2e-4);
    EXPECT_EQ(static_cast<bool>(r.converged[static_cast<std::size_t>(c)]), r.final_rel_residual[static_cast<std::size_t>(c)] <= 1.05e-3);
  }
}
