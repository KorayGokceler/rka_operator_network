#include <gtest/gtest.h>
#include "test_utils.hpp"

using namespace rka;
using namespace rka::solver;
using namespace rka::test;

TEST(Direct, MultiRhsAndInPlace) {
  const int n = 120, nrhs = 5;
  MatrixXc A = random_dense(n, 3) + 6.0 * MatrixXc::Identity(n, n);
  MatrixXc B = MatrixXc::Random(n, nrhs);
  DenseLUSolver lu(A);
  MatrixXc X = lu.solve(B);
  EXPECT_LT((A * X - B).norm() / B.norm(), 1e-12);
  VectorXc x = lu.solve(VectorXc(B.col(2)));
  EXPECT_LT((x - X.col(2)).norm(), 1e-12);
  MatrixXc A2 = A;
  DenseLUSolver lu2(std::move(A2));  // in-place factorisation, consumes A2
  MatrixXc X2 = lu2.solve(B);
  EXPECT_LT((X2 - X).norm() / X.norm(), 1e-12);
  EXPECT_LT(DenseLUSolver::relative_residual(A, X.col(0), B.col(0)), 1e-12);
  // as preconditioner: GMRES converges in one iteration
  DenseOperator op(A);
  VectorXc xs;
  SolverOptions o;
  o.tol = 1e-8;
  auto r = gmres(op, VectorXc(B.col(0)), xs, o, &lu);
  EXPECT_TRUE(r.converged);
  EXPECT_LE(r.iterations, 1);
  EXPECT_THROW(DenseLUSolver(MatrixXc::Zero(3, 4)), std::invalid_argument);
}

TEST(Operators, SparseOperatorMatchesEigenAndOwnership) {
  SpMat A = helmholtz2d(40, 40);
  SparseOperator<cplx> op(A);
  VectorXc x = random_vec(A.rows()), y, yref = A * x;
  op.apply(x, y);
  EXPECT_LT((y - yref).norm(), 1e-12 * yref.norm());
  SpMat copy = A;
  SparseOperator<cplx> owning(std::move(copy));
  owning.apply(x, y);
  EXPECT_LT((y - yref).norm(), 1e-12 * yref.norm());
  // non-compressed matrix
  SpMat U = A;
  U.reserve(Eigen::VectorXi::Constant(U.rows(), 8));
  U.coeffRef(0, 5) += cplx(0.0);  // insertion switches to uncompressed mode
  ASSERT_FALSE(U.isCompressed());
  SparseOperator<cplx> opu(U);
  opu.apply(x, y);
  EXPECT_LT((y - U * x).norm(), 1e-12 * yref.norm());
  SpMat nonsq(3, 4);
  EXPECT_THROW(SparseOperator<cplx>{nonsq}, std::invalid_argument);
}

TEST(Operators, CountingPreconditioner) {
  MatrixXc A = diag_dominant(40);
  DiagonalPreconditioner d(A);
  CountingPreconditioner cp(d);
  DenseOperator op(A);
  VectorXc b = random_vec(40), x;
  SolverOptions o;
  o.tol = 1e-10;
  auto r = gmres(op, b, x, o, &cp);
  EXPECT_EQ(cp.count(), r.precond_applies);
  EXPECT_GT(cp.count(), 0);
}

TEST(Operators, BlockPartitionBuilders) {
  auto p = BlockPartition::contiguous(10, 4);
  EXPECT_EQ(p.num_blocks(), 3);
  EXPECT_EQ(p.block_size(2), 2);
  std::vector<int> lab{2, 0, 2, -1, 1, 0};
  auto q = BlockPartition::from_labels(lab);
  EXPECT_EQ(q.num_blocks(), 3);
  EXPECT_EQ(q.block_size(0), 2);
  EXPECT_EQ(q.indices.size(), 5u);
}
