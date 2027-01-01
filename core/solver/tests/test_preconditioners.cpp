#include <gtest/gtest.h>
#include "test_utils.hpp"

using namespace rka;
using namespace rka::solver;
using namespace rka::test;

namespace {
SolverOptions opts(double tol = 1e-6, int restart = 50, int max_iter = 4000) {
  SolverOptions o;
  o.tol = tol;
  o.restart = restart;
  o.max_iter = max_iter;
  return o;
}
int iters(const LinearOperator& A, const VectorXc& b, const SolverOptions& o, const Preconditioner* M,
          bool* ok = nullptr) {
  VectorXc x;
  auto r = gmres(A, b, x, o, M);
  if (ok) *ok = r.converged;
  return r.converged ? r.iterations : o.max_iter;
}
}  // namespace

TEST(Precond, DiagonalExactOnDiagonalMatrixAndHandlesZeros) {
  VectorXc d(4);
  d << cplx(2, 1), cplx(0, 0), cplx(-1, 3), cplx(5, 0);
  DiagonalPreconditioner P(d);
  VectorXc r = random_vec(4), z;
  P.apply(r, z);
  for (int i = 0; i < 4; ++i) {
    cplx expect = (i == 1) ? r[i] : r[i] / d[i];
    EXPECT_LT(std::abs(z[i] - expect), 1e-14);
  }
  EXPECT_EQ(P.num_zero_diagonal(), 1);
  SpMat A = helmholtz2d(10, 10);
  DiagonalPreconditioner Ps(A);
  EXPECT_EQ(Ps.size(), 100);
}

TEST(Precond, BlockJacobiIsExactInverseOfBlockDiagonalMatrix) {
  // block-diagonal matrix with scrambled index sets: apply() must equal A^{-1}.
  const int n = 60;
  std::vector<index_t> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937 g(5);
  std::shuffle(perm.begin(), perm.end(), g);
  std::vector<std::vector<index_t>> lists;
  MatrixXc A = MatrixXc::Zero(n, n);
  int s = 0;
  for (int nb : {7, 1, 12, 20, 9, 11}) {
    std::vector<index_t> l(perm.begin() + s, perm.begin() + s + nb);
    MatrixXc B = random_dense(nb, 100 + s) + 4.0 * MatrixXc::Identity(nb, nb);
    for (int i = 0; i < nb; ++i)
      for (int j = 0; j < nb; ++j) A(l[i], l[j]) = B(i, j);
    lists.push_back(l);
    s += nb;
  }
  auto part = BlockPartition::from_lists(lists);
  SpMat As = A.sparseView();
  VectorXc r = random_vec(n, 9), zd, zs, zf, zref = DenseLUSolver(A).solve(r);
  BlockJacobiPreconditioner<cplx> Pd(A, part), Ps(As, part);
  BlockJacobiPreconditioner<cplxf> Pf(As, part);
  Pd.apply(r, zd);
  Ps.apply(r, zs);
  Pf.apply(r, zf);
  EXPECT_LT((zd - zref).norm() / zref.norm(), 1e-12);
  EXPECT_LT((zs - zref).norm() / zref.norm(), 1e-12);
  EXPECT_LT((zf - zref).norm() / zref.norm(), 1e-4);
  EXPECT_EQ(Pd.num_blocks(), 6);
  EXPECT_EQ(Pd.max_block_size(), 20);
  EXPECT_EQ(Pd.num_regularized(), 0);
  // unlisted unknowns become singleton blocks
  BlockPartition half = BlockPartition::from_lists({lists[0]});
  BlockJacobiPreconditioner<cplx> Ph(As, half);
  EXPECT_EQ(Ph.num_blocks(), 1 + (n - 7));
  // overlapping blocks are rejected
  EXPECT_THROW(BlockJacobiPreconditioner<cplx>(As, BlockPartition::from_lists({{0, 1}, {1, 2}})), std::invalid_argument);
}

TEST(Precond, BlockJacobiRegularizesSingularBlock) {
  MatrixXc A = MatrixXc::Zero(4, 4);
  A(0, 0) = 1;
  A(1, 1) = 2;  // rows 2,3 of the 2x2 block are zero -> singular
  BlockJacobiPreconditioner<cplx> P(A, BlockPartition::from_lists({{0, 1}, {2, 3}}));
  EXPECT_EQ(P.num_regularized(), 1);
  VectorXc z, r = VectorXc::Ones(4);
  P.apply(r, z);
  EXPECT_TRUE(z.allFinite());
}

TEST(Precond, Ilu0IsExactOnTridiagonal) {
  const int n = 200;
  std::vector<Eigen::Triplet<cplx>> t;
  for (int i = 0; i < n; ++i) {
    t.emplace_back(i, i, cplx(3, 1));
    if (i > 0) t.emplace_back(i, i - 1, cplx(-1, 0.3));
    if (i < n - 1) t.emplace_back(i, i + 1, cplx(-0.5, -0.2));
  }
  SpMat A(n, n);
  A.setFromTriplets(t.begin(), t.end());
  MatrixXc Ad = A;
  VectorXc r = random_vec(n, 2), z, zref = DenseLUSolver(Ad).solve(r);
  ILU0Preconditioner<cplx> P(A);
  P.apply(r, z);
  EXPECT_LT((z - zref).norm() / zref.norm(), 1e-12);
  ILU0Preconditioner<cplxf> Pf(A);
  Pf.apply(r, z);
  EXPECT_LT((z - zref).norm() / zref.norm(), 1e-4);
  EXPECT_EQ(P.num_boosted_pivots(), 0);
  // domain-decomposed variant is only approximate but must be a sane preconditioner
  ILU0Options o;
  o.num_parts = 4;
  ILU0Preconditioner<cplx> Pp(A, o);
  Pp.apply(r, z);
  EXPECT_TRUE(z.allFinite());
}

TEST(Precond, Ilu0BoostsZeroPivotsAndInsertsMissingDiagonal) {
  std::vector<Eigen::Triplet<cplx>> t{{0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}, {2, 2, 2.0}};
  SpMat A(3, 3);
  A.setFromTriplets(t.begin(), t.end());  // (0,0) missing -> zero pivot
  ILU0Preconditioner<cplx> P(A);
  EXPECT_GE(P.num_boosted_pivots(), 1);
  VectorXc z, r = VectorXc::Ones(3);
  P.apply(r, z);
  EXPECT_TRUE(z.allFinite());
}

TEST(Precond, SaiWithFullPatternIsExactInverse) {
  const int n = 25;
  MatrixXc A = random_dense(n, 3) + 5.0 * MatrixXc::Identity(n, n);
  SpMat As = A.sparseView();
  SAIPreconditioner<cplx> P(As);
  VectorXc r = random_vec(n, 4), z, zref = DenseLUSolver(A).solve(r);
  P.apply(r, z);
  EXPECT_LT((z - zref).norm() / zref.norm(), 1e-10);
  EXPECT_EQ(P.nnz(), n * n);
  // diagonal matrix
  SpMat D(n, n);
  D.setIdentity();
  D *= cplx(0, 2);
  SAIPreconditioner<cplx> Pd(D);
  Pd.apply(r, z);
  EXPECT_LT((z - r / cplx(0, 2)).norm(), 1e-12);
}

TEST(Precond, SaiPatternLimitsAreRespected) {
  SpMat A = helmholtz2d(30, 30);
  SAIOptions o;
  o.pattern_max_nnz = 3;
  o.matrix_max_nnz = 5;
  SAIPreconditioner<cplxf> P(A, o);
  EXPECT_LE(P.nnz(), 3 * A.rows());
  EXPECT_GT(P.nnz(), 2 * A.rows());
  VectorXc z, r = random_vec(A.rows());
  P.apply(r, z);
  EXPECT_TRUE(z.allFinite());
}

// --- iteration-count reduction on the sparse Helmholtz problem -------------------------------
// adaptive_fill: rows of a dense part get a longer pattern, the others keep the two limits exactly.
TEST(Precond, SaiAdaptivePatternFollowsTheRowDensity) {
  const index_t n = 200, half = 100;  // rows 0..99: 11 entries, rows 100..199: 61 entries
  std::vector<Eigen::Triplet<cplx>> t;
  for (index_t i = 0; i < n; ++i)
    for (index_t j = 0; j < n; ++j) {
      const index_t d = std::abs(i - j);
      if (i / half == j / half && std::min(d, half - d) <= (i < half ? 5 : 30))  // two periodic bands
        t.emplace_back(i, j, d == 0 ? cplx(3.0, -1.0) : cplx(1.0, 0.3) / (1.0 + static_cast<double>(std::min(d, half - d))));
    }
  SpMat A(n, n);
  A.setFromTriplets(t.begin(), t.end());
  SAIOptions o;
  o.pattern_max_nnz = 5;
  o.matrix_max_nnz = 9;
  const SAIPreconditioner<cplx> fixed(A, o);
  o.adaptive_fill = 0.25;
  o.adaptive_max = 12;
  const SAIPreconditioner<cplx> P(A, o);
  const auto &M = P.matrix(), &F = fixed.matrix();
  for (index_t i = 0; i < n; ++i) EXPECT_EQ(M.rowptr[i + 1] - M.rowptr[i], i < half ? 5 : 12) << i;  // 61 / 4 is above adaptive_max
  for (std::int64_t p = 0; p < M.rowptr[half]; ++p) {
    ASSERT_EQ(M.col[p], F.col[p]);
    ASSERT_EQ(M.val[p], F.val[p]);
  }
  SpMat U = A;  // same limits when the matrix is not compressed
  U.uncompress();
  EXPECT_EQ(SAIPreconditioner<cplx>(U, o).nnz(), P.nnz());
  o.matrix_max_nnz = 0;
  EXPECT_THROW(SAIPreconditioner<cplx>(A, o), std::invalid_argument);
}

TEST(Precond, ReduceIterationsOnSparseHelmholtz2D) {
  const int nx = 100, ny = 100;  // N = 10000
  SpMat A = helmholtz2d(nx, ny, 0.4, 0.1);
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 5);
  SolverOptions o = opts(1e-6, 50, 3000);
  const int it_none = iters(op, b, o, nullptr);

  DiagonalPreconditioner jac(A);
  auto part = tile_partition2d(nx, ny, 20, 20);
  BlockJacobiPreconditioner<cplx> bj(A, part);
  ILU0Preconditioner<cplx> ilu(A);
  SAIPreconditioner<cplx> sai(A);

  bool ok;
  const int it_jac = iters(op, b, o, &jac, &ok);
  EXPECT_TRUE(ok);
  const int it_bj = iters(op, b, o, &bj, &ok);
  EXPECT_TRUE(ok);
  const int it_ilu = iters(op, b, o, &ilu, &ok);
  EXPECT_TRUE(ok);
  const int it_sai = iters(op, b, o, &sai, &ok);
  EXPECT_TRUE(ok);
  std::printf("Helmholtz2D N=%d: none %d, jacobi %d, blockjacobi %d, ilu0 %d, sai %d\n", int(A.rows()), it_none, it_jac,
              it_bj, it_ilu, it_sai);
  EXPECT_LT(it_bj, it_none);
  EXPECT_LT(it_ilu, 0.5 * it_none);
  EXPECT_LT(it_sai, 0.8 * it_none);
  EXPECT_LE(it_jac, it_none);
}

TEST(Precond, ReduceIterationsOnSparseHelmholtz3D) {
  SpMat A = helmholtz3d(30, 30, 30, 0.5, 0.1);  // N = 27000
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 6);
  SolverOptions o = opts(1e-6, 50, 3000);
  const int it_none = iters(op, b, o, nullptr);
  ILU0Preconditioner<cplx> ilu(A);
  SAIPreconditioner<cplx> sai(A);
  const int it_ilu = iters(op, b, o, &ilu);
  const int it_sai = iters(op, b, o, &sai);
  std::printf("Helmholtz3D N=%d: none %d, ilu0 %d, sai %d\n", int(A.rows()), it_none, it_ilu, it_sai);
  EXPECT_LT(it_ilu, 0.6 * it_none);
  EXPECT_LT(it_sai, it_none);
}

// --- single-precision storage gives the same iteration counts (+-10%) -------------------------
TEST(Precond, FloatStorageSameIterationCounts) {
  const int nx = 100, ny = 100;
  SpMat A = helmholtz2d(nx, ny, 0.4, 0.1);
  SpMatF Af = to_float(A);
  SparseOperator<cplx> op(A);
  VectorXc b = random_vec(A.rows(), 7);
  SolverOptions o = opts(1e-6, 50, 3000);
  auto part = tile_partition2d(nx, ny, 8, 8);
  auto near = [](int x, int y) { return std::abs(x - y) <= std::max(1.0, 0.1 * std::max(x, y)); };

  BlockJacobiPreconditioner<cplx> bj_d(A, part);
  BlockJacobiPreconditioner<cplxf> bj_f(Af, part);  // float input -> float storage
  BlockJacobiPreconditioner<cplxf> bj_m(A, part);   // double input -> float storage
  ILU0Preconditioner<cplx> ilu_d(A);
  ILU0Preconditioner<cplxf> ilu_f(Af);
  SAIPreconditioner<cplx> sai_d(A);
  SAIPreconditioner<cplxf> sai_f(Af);
  const int a1 = iters(op, b, o, &bj_d), a2 = iters(op, b, o, &bj_f), a3 = iters(op, b, o, &bj_m);
  EXPECT_TRUE(near(a1, a2) && near(a1, a3)) << a1 << " " << a2 << " " << a3;
  const int c1 = iters(op, b, o, &ilu_d), c2 = iters(op, b, o, &ilu_f);
  EXPECT_TRUE(near(c1, c2)) << c1 << " " << c2;
  const int d1 = iters(op, b, o, &sai_d), d2 = iters(op, b, o, &sai_f);
  EXPECT_TRUE(near(d1, d2)) << d1 << " " << d2;
  EXPECT_LT(ilu_f.memory_bytes(), 0.7 * ilu_d.memory_bytes());
  EXPECT_LT(sai_f.memory_bytes(), 0.7 * sai_d.memory_bytes());
  // mixed-precision operator: float matrix applied to double vectors
  SparseOperator<cplxf> opf(Af);
  VectorXc y1, y2;
  op.apply(b, y1);
  opf.apply(b, y2);
  EXPECT_LT((y1 - y2).norm() / y1.norm(), 1e-6);
}

// --- dense systems whose near-field (local part) is the preconditioner matrix -----------------
TEST(Precond, NearFieldOfDenseBandedSystemPreconditionsDenseSolve) {
  auto pr = make_banded_far(1500, 8, 0.05, 1.0);
  DenseOperator op(pr.Z);
  VectorXc b = random_vec(pr.Z.rows(), 13);
  SolverOptions o = opts(1e-6, 60, 1500);
  bool ok0;
  const int it_none = iters(op, b, o, nullptr, &ok0);
  BlockJacobiPreconditioner<cplxf> bj(pr.near, BlockPartition::contiguous(1500, 40));
  ILU0Preconditioner<cplxf> ilu(pr.near);
  SAIPreconditioner<cplxf> sai(pr.near);
  bool ok1, ok2, ok3;
  const int it_bj = iters(op, b, o, &bj, &ok1);
  const int it_ilu = iters(op, b, o, &ilu, &ok2);
  const int it_sai = iters(op, b, o, &sai, &ok3);
  std::printf("DenseBanded N=1500 near nnz/row=%.0f: none %d%s, blockjacobi %d, ilu0 %d, sai %d\n",
              double(pr.near.nonZeros()) / 1500, it_none, ok0 ? "" : " (no conv.)", it_bj, it_ilu, it_sai);
  EXPECT_TRUE(ok1 && ok2 && ok3);
  EXPECT_LT(it_bj, it_none);
  EXPECT_LT(it_ilu, it_none / 4);
  EXPECT_LT(it_sai, it_none);
  VectorXc x, xref = DenseLUSolver(pr.Z).solve(b);
  auto r = gmres(op, b, x, opts(1e-10, 60, 1500), &ilu);
  EXPECT_TRUE(r.converged);
  EXPECT_LT((x - xref).norm() / xref.norm(), 1e-7);
  VectorXc xb;
  auto rb = bicgstab(op, b, xb, opts(1e-10, 60, 1500), &ilu);
  EXPECT_TRUE(rb.converged);
  EXPECT_LT((xb - xref).norm() / xref.norm(), 1e-7);
}

TEST(Precond, NearFieldOfDenseSphereEfieLikeSystem) {
  // Fibonacci-sphere single-layer kernel + hypersingular-like term (indefinite, ill-conditioned).
  auto pr = make_dense_near(1500, 8.0, 4.0, 0.3, 1.5);
  DenseOperator op(pr.Z);
  VectorXc b = random_vec(pr.Z.rows(), 13);
  SolverOptions o = opts(1e-6, 60, 1500);
  const int it_none = iters(op, b, o, nullptr);
  BlockJacobiPreconditioner<cplxf> bj(pr.near, pr.part);
  ILU0Preconditioner<cplxf> ilu(pr.near);
  SAIPreconditioner<cplxf> sai(pr.near);
  bool ok1, ok2, ok3;
  const int it_bj = iters(op, b, o, &bj, &ok1);
  const int it_ilu = iters(op, b, o, &ilu, &ok2);
  const int it_sai = iters(op, b, o, &sai, &ok3);
  std::printf("DenseSphere N=1500 near nnz/row=%.0f: none %d, blockjacobi %d (blocks %d), ilu0 %d, sai %d\n",
              double(pr.near.nonZeros()) / 1500, it_none, it_bj, int(bj.num_blocks()), it_ilu, it_sai);
  EXPECT_TRUE(ok1 && ok2 && ok3);
  EXPECT_LE(it_bj, it_none);
  EXPECT_LT(it_ilu, 0.75 * it_none);
  EXPECT_LT(it_sai, 0.75 * it_none);
}
