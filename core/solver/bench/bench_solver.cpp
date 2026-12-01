// Small benchmark: setup time, apply time and GMRES iterations per preconditioner.
// Usage: rka_solver_bench [quick]
#include <chrono>
#include <cstdio>
#include <cstring>
#include "../tests/test_utils.hpp"

using namespace rka;
using namespace rka::solver;
using namespace rka::test;
using Clock = std::chrono::steady_clock;

static double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

struct Row {
  const char* name;
  double setup, apply_ms;
  int its;
  double mem_mb;
  bool ok;
};

static void print_header(const char* title, index_t n, double nnz_row) {
  std::printf("\n== %s: N=%lld, nnz/row=%.0f ==\n", title, (long long)n, nnz_row);
  std::printf("%-22s %9s %11s %8s %9s\n", "preconditioner", "setup[s]", "apply[ms]", "iters", "mem[MB]");
}

template <class Pre>
static void run_pre(const char* name, const LinearOperator& A, const VectorXc& b, const SolverOptions& o,
                    std::function<std::unique_ptr<Pre>()> make, double* mem_mb_out = nullptr) {
  double t0 = now();
  auto P = make();
  double setup = now() - t0;
  VectorXc z, r = b;
  P->apply(r, z);  // warm-up
  const int reps = 5;
  t0 = now();
  for (int i = 0; i < reps; ++i) P->apply(r, z);
  double apply_ms = 1e3 * (now() - t0) / reps;
  VectorXc x;
  auto res = gmres(A, b, x, o, P.get());
  std::printf("%-22s %9.3f %11.2f %8s %9.1f\n", name, setup, apply_ms,
              res.converged ? std::to_string(res.iterations).c_str() : (">" + std::to_string(o.max_iter)).c_str(),
              P->memory_bytes() / 1e6);
}

// memory_bytes() helper for the diagonal preconditioner (none provided natively)
struct DiagWrap : DiagonalPreconditioner {
  using DiagonalPreconditioner::DiagonalPreconditioner;
  std::size_t memory_bytes() const { return size() * sizeof(cplx); }
};

template <class SpM>
static void bench_case(const char* title, const SpM& A, const BlockPartition& part, const VectorXc& b, double tol,
                       int max_iter, SAIOptions sai_opt = {}) {
  SparseOperator<typename SpM::Scalar> opA(A);
  SolverOptions o;
  o.tol = tol;
  o.restart = 50;
  o.max_iter = max_iter;
  print_header(title, A.rows(), double(A.nonZeros()) / A.rows());
  {
    VectorXc x;
    auto res = gmres(opA, b, x, o);
    std::printf("%-22s %9s %11s %8s %9s\n", "none", "-", "-",
                res.converged ? std::to_string(res.iterations).c_str() : (">" + std::to_string(max_iter)).c_str(), "-");
  }
  run_pre<DiagWrap>("jacobi", opA, b, o, [&] { return std::make_unique<DiagWrap>(A); });
  run_pre<BlockJacobiPreconditioner<cplx>>("blockjacobi (double)", opA, b, o,
                                           [&] { return std::make_unique<BlockJacobiPreconditioner<cplx>>(A, part); });
  run_pre<BlockJacobiPreconditioner<cplxf>>("blockjacobi (float)", opA, b, o,
                                            [&] { return std::make_unique<BlockJacobiPreconditioner<cplxf>>(A, part); });
  run_pre<ILU0Preconditioner<cplx>>("ilu0 (double)", opA, b, o, [&] { return std::make_unique<ILU0Preconditioner<cplx>>(A); });
  run_pre<ILU0Preconditioner<cplxf>>("ilu0 (float)", opA, b, o, [&] { return std::make_unique<ILU0Preconditioner<cplxf>>(A); });
  ILU0Options dd;
  dd.num_parts = 0;
  run_pre<ILU0Preconditioner<cplxf>>("ilu0 DD (float,thr)", opA, b, o,
                                     [&] { return std::make_unique<ILU0Preconditioner<cplxf>>(A, dd); });
  run_pre<SAIPreconditioner<cplx>>("sai (double)", opA, b, o, [&] { return std::make_unique<SAIPreconditioner<cplx>>(A, sai_opt); });
  run_pre<SAIPreconditioner<cplxf>>("sai (float)", opA, b, o, [&] { return std::make_unique<SAIPreconditioner<cplxf>>(A, sai_opt); });
}

// Near-field-like operator: 3D grid, (2r+1)^3 stencil, Green's-function-like entries.
static SpMat stencil3d(int n, int rad, double k) {
  std::vector<Eigen::Triplet<cplx>> t;
  auto id = [&](int i, int j, int l) { return i + n * (j + n * l); };
  for (int l = 0; l < n; ++l)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        for (int dl = -rad; dl <= rad; ++dl)
          for (int dj = -rad; dj <= rad; ++dj)
            for (int di = -rad; di <= rad; ++di) {
              int a = i + di, b = j + dj, c = l + dl;
              if (a < 0 || b < 0 || c < 0 || a >= n || b >= n || c >= n) continue;
              double r = std::sqrt(double(di * di + dj * dj + dl * dl));
              cplx v = (r == 0) ? cplx(3.0, -0.5) : std::exp(cplx(0, -k * r)) / (3.0 * r) * 0.5;
              t.emplace_back(id(i, j, l), id(a, b, c), v);
            }
  SpMat A(n * n * n, n * n * n);
  A.setFromTriplets(t.begin(), t.end());
  return A;
}

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
#ifdef _OPENMP
  std::printf("OpenMP threads: %d\n", omp_get_max_threads());
#endif
  {
    int nx = quick ? 100 : 200;
    SpMat A = helmholtz2d(nx, nx, 0.4, 0.1);
    VectorXc b = random_vec(A.rows(), 1);
    bench_case("Helmholtz 2D", A, tile_partition2d(nx, nx, 10, 10), b, 1e-6, 3000);
  }
  {
    int nx = quick ? 25 : 40;
    SpMat A = helmholtz3d(nx, nx, nx, 0.5, 0.1);
    VectorXc b = random_vec(A.rows(), 1);
    auto part = BlockPartition::contiguous(A.rows(), 125);
    bench_case("Helmholtz 3D", A, part, b, 1e-6, 3000);
  }
  {
    int n = quick ? 20 : 36;
    SpMat A = stencil3d(n, 2, 0.5);
    VectorXc b = random_vec(A.rows(), 1);
    // blocks: 5x5x5 boxes
    std::vector<int> lab(A.rows());
    for (int l = 0; l < n; ++l)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          int nb = (n + 4) / 5;
          lab[i + n * (j + n * l)] = (i / 5) + nb * ((j / 5) + nb * (l / 5));
        }
    SAIOptions so;
    so.pattern_max_nnz = 30;
    so.matrix_max_nnz = 40;
    bench_case("Near-field-like 3D stencil (r=2)", A, BlockPartition::from_labels(lab), b, 1e-6, 500, so);
  }
  if (!quick) {
    auto pr = make_dense_near(3000, 8.0, 3.0);
    DenseOperator op(pr.Z);
    VectorXc b = random_vec(pr.Z.rows(), 3);
    SolverOptions o;
    o.tol = 1e-6;
    o.restart = 60;
    o.max_iter = 1500;
    print_header("Dense sphere SLP, near-field preconditioner", pr.Z.rows(), double(pr.near.nonZeros()) / pr.Z.rows());
    VectorXc x;
    auto r0 = gmres(op, b, x, o);
    std::printf("%-22s %9s %11s %8d\n", "none", "-", "-", r0.iterations);
    run_pre<BlockJacobiPreconditioner<cplxf>>("blockjacobi (float)", op, b, o,
                                              [&] { return std::make_unique<BlockJacobiPreconditioner<cplxf>>(pr.near, pr.part); });
    run_pre<ILU0Preconditioner<cplxf>>("ilu0 (float)", op, b, o, [&] { return std::make_unique<ILU0Preconditioner<cplxf>>(pr.near); });
    run_pre<SAIPreconditioner<cplxf>>("sai (float)", op, b, o, [&] { return std::make_unique<SAIPreconditioner<cplxf>>(pr.near); });
  }
  return 0;
}
