# core/solver — Krylov solvers and preconditioners

Header-only C++20 library (`rka::solver`, CMake target `rka_solver` / alias `rka::solver`,
links `rka::common`). Complex, non-Hermitian systems (MoM / MLFMA). Everything operates on the
`rka::LinearOperator` / `rka::Preconditioner` interfaces of `core/common`.
Vectors are always `VectorXc` (double); preconditioner *storage* may be single precision.

```cpp
#include "rka/solver/solver.hpp"   // umbrella header
using namespace rka; using namespace rka::solver;
```

## Iterative solvers (`gmres.hpp`, `bicgstab.hpp`)

```cpp
SolverResult gmres  (const LinearOperator& A, const VectorXc& b, VectorXc& x,
                     const SolverOptions& opt = {}, const Preconditioner* M = nullptr);
SolverResult fgmres (...same...);   // flexible: M may change from call to call
SolverResult bicgstab(...same...);
SolverResult solve(SolverType type, ...same...);        // factory.hpp, SolverType::{GMRES,FGMRES,BiCGStab}
SolverType   parse_solver_type(std::string);            // "gmres" | "fgmres" | "bicgstab"
```

`x` is in/out: if `x.size()==N` and `opt.use_initial_guess` (default) it is the **initial guess**
(monostatic sweep: pass the previous angle's solution), otherwise the solve starts from zero.
If `x == 0` the initial-residual matvec is skipped. `b == 0` returns `x = 0` immediately.

```cpp
struct SolverOptions {
  double tol = 1e-3;          // relative residual ||b - A x|| / ||b||  (TRUE residual, right precond.)
  int max_iter = 1000;        // Krylov iterations
  int restart = 50;           // GMRES/FGMRES restart m
  int verbose = 0;            // 0 silent, 1 summary (stderr), 2 per iteration (stderr)
  bool reorthogonalize = false;     // 2nd Gram-Schmidt pass
  bool use_initial_guess = true;
  bool verify_true_residual = true; // recompute b-Ax when the implicit estimate says "converged"
  std::function<bool(int iteration, double rel_residual)> callback;  // return false -> abort
  const std::atomic<bool>* stop_flag = nullptr;                      // checked every iteration
};
struct SolverResult {
  bool converged, cancelled, breakdown;
  int iterations;        // Krylov iterations (GMRES: 1 matvec each; BiCGStab: 2 matvecs each)
  int matvecs;           // total operator applications incl. true-residual recomputations
  int precond_applies;
  double final_rel_residual;             // true residual unless cancelled
  std::vector<double> residual_history;  // implicit relative residual after every iteration
  double seconds;
};
```

* The callback receives the 1-based iteration number and the implicit relative residual; it is
  called after every iteration (BiCGStab: also after the half step that converges). Returning
  `false` (or setting `*stop_flag`) stops after the current iteration, the partial solution is
  written to `x`, `cancelled = true`.
* **GMRES(m)**: right preconditioning, modified Gram-Schmidt, complex Givens rotations. The
  Arnoldi vectors are allocated lazily (early convergence stays cheap); the operator writes
  directly into the next basis vector, so memory is `(m+1) N` + 1 temporary vectors
  (m=50, N=1e6: 816 MB + 48 MB). The implicit residual is monotone; the true residual is
  recomputed at every restart and at the end.
* **FGMRES(m)**: additionally stores the `m` preconditioned vectors (`2m+1` vectors), allows
  variable preconditioners such as `InnerSolvePreconditioner` (inner GMRES/BiCGStab on a
  coarse operator, `inner_solve.hpp`).
* **BiCGStab**: right preconditioned; 7 work vectors independent of the iteration count; the
  true residual is checked on convergence and the recurrences restarted if the recurrence
  residual drifted; breakdown (rho/omega ≈ 0) triggers a restart from the true residual.
* Vector kernels (`vector_ops.hpp`: dot, norm, axpy, fused linear combination ...) are
  OpenMP-parallel above 32k entries and use hand-written real arithmetic.

## Preconditioners (all implement `rka::Preconditioner`)

Storage scalar `Scalar ∈ {cplx, cplxf}` is a template parameter; constructors accept any
row-major `Eigen::SparseMatrix<S, RowMajor, I>` (e.g. the MLFMA near field stored in
`cplxf`), `apply()` takes and returns double-precision vectors and accumulates in double.

| class | header | setup input | notes |
|---|---|---|---|
| `DiagonalPreconditioner` | diagonal.hpp | `VectorXc`, sparse, or dense | zero diagonal entries -> identity |
| `BlockJacobiPreconditioner<Scalar>(A, BlockPartition, BlockJacobiOptions)` | block_jacobi.hpp | sparse or dense `A` | dense diagonal blocks, in-place LU with partial pivoting, block-parallel setup/apply; singular blocks are regularised (`num_regularized()`); unknowns not in the partition become 1x1 blocks |
| `ILU0Preconditioner<Scalar>(A, ILU0Options)` | ilu0.hpp | sparse `A` | pattern of A; missing diagonals inserted; pivot boosting (`pivot_tol`), optional relative complex diagonal shift (`diag_shift`); `num_parts>1` (0 = #threads) gives a domain-decomposed ILU (couplings between row-parts dropped) with parallel setup/apply |
| `SAIPreconditioner<Scalar>(A, SAIOptions)` | sai.hpp | sparse `A` | Frobenius-norm minimisation min‖I − M Ã‖_F, row-wise QR least squares in double, OpenMP; apply = one parallel SpMV |

`BlockPartition` (sparse_utils.hpp): CSR-like `offsets`/`indices`; builders `from_lists`,
`contiguous(n, bs)`, `from_labels(labels)` (labels = leaf-box id of every unknown).

SAI controls: `drop_tol` (relative threshold), `matrix_max_nnz` (largest entries of each row of
A used in the LS problems -> bounds |I|), `pattern_max_nnz` (nnz per row of M -> bounds memory
and |J|); cost per row O(|I||J|²). Rank-deficient LS problems fall back to a complete
orthogonal decomposition (`num_rank_deficient()`). `adaptive_fill > 0` lets both limits follow the number of entries of each
row (up to `adaptive_max`), for EFIE matrices of meshes with finely meshed regions; 0 (default) keeps them fixed. `make_preconditioner<Scalar>(A, PreconditionerConfig)`
(factory.hpp) builds any of them from `PrecondType::{None,Jacobi,BlockJacobi,ILU0,SAI}` /
`parse_precond_type("block_jacobi")`.

Every preconditioner reports `memory_bytes()` (and `setup_seconds()`).

## Direct solver and operators

* `DenseLUSolver(const MatrixXc&)` / `DenseLUSolver(MatrixXc&&)` (in-place, no second N² copy):
  `solve(VectorXc)`, `solve(MatrixXc)` (multi-RHS); also a `Preconditioner`. `direct_solve(A, b)`.
* `SparseOperator<Scalar, StorageIndex=int>(const SpMat&)` — LinearOperator over an Eigen
  row-major sparse matrix of any stored scalar, double-precision vectors, OpenMP; non-owning for
  an lvalue, owning for an rvalue / `shared_ptr`.
* `CountingOperator(op)` / `CountingPreconditioner(p)` — thread-safe application counters.
* `CsrMatrix<Scalar>` (64-bit row pointers, 32-bit columns) — internal factor storage.

## Tests and benchmark

`ctest` target `rka_solver_tests` (34 tests): dense diagonally dominant and complex-symmetric
systems, 2D/3D Helmholtz-like sparse matrices (vs. `SparseLU`), restart behaviour, initial
guess, cancellation (callback and stop flag), monotone GMRES history, FGMRES with a variable
(inner-solve) preconditioner, exactness of the preconditioners on structured matrices
(block-diagonal, tridiagonal, full-pattern SAI), iteration reduction on Helmholtz and on dense
systems preconditioned with their near-field, float vs. double storage, operators.
`rka_solver_bench [quick]` prints the table below.

## Performance (4 shared cores, GMRES(50), tol 1e-6; setup / single apply)

| problem | N | nnz/row | precond | setup [s] | apply [ms] | iterations | memory [MB] |
|---|---|---|---|---|---|---|---|
| Helmholtz 2D (kh=0.4, shift 0.1) | 40000 | 5 | none | - | - | 872 | - |
| | | | Jacobi | 0.001 | 0.01 | 872 | 0.6 |
| | | | block-Jacobi 10x10, float | 0.025 | 0.94 | 879 | 32.5 |
| | | | ILU(0), float | 0.002 | 0.47 | 279 | 3.0 |
| | | | ILU(0) DD (4 parts), float | 0.001 | 0.13 | 321 | 3.0 |
| | | | SAI, float | 0.020 | 0.09 | 469 | 2.7 |
| Helmholtz 3D (kh=0.5, shift 0.1) | 64000 | 7 | none | - | - | 765 | - |
| | | | block-Jacobi 125, float | 0.078 | 2.36 | 482 | 64.8 |
| | | | ILU(0), float | 0.004 | 1.06 | 239 | 6.3 |
| | | | ILU(0) DD, float | 0.002 | 0.24 | 277 | 6.2 |
| | | | SAI, float | 0.048 | 0.15 | 389 | 5.8 |
| Near-field-like 3D stencil (Green-like entries) | 46656 | 113 | none | - | - | 39 | - |
| | | | block-Jacobi 125, float | 0.044 | 1.57 | 21 | 44.2 |
| | | | ILU(0), double / float | 0.265 / 0.244 | 24.2 / 15.8 | 8 / 8 | 106 / 64 |
| | | | ILU(0) DD, float | 0.077 | 3.16 | 15 | 57.4 |
| | | | SAI (pattern 30, A~ 40), double / float | 1.14 / 1.16 | 0.89 / 0.85 | 22 / 22 | 28.4 / 17.2 |
| Dense sphere, EFIE-like (near field as M) | 3000 | 50 | none | - | - | 98 | - |
| | | | Jacobi / block-Jacobi / ILU(0) / SAI (float) | | | 152 / 93 / 51 / 36 | |

Float and double storage give identical iteration counts in all cases above (tests allow ±10%).
Extrapolation to the 1M-unknown MLFMA target (≈300 nnz/row near field): ILU(0) setup
O(nnz · row length) ≈ a minute serial, one apply ≈ 1 s serial (triangular solves are
sequential — use `num_parts = 0` for a threaded domain-decomposed version); SAI setup
≈ 25-60 s on 4 cores with `pattern_max_nnz≈30`, apply ≈ 20 ms; block-Jacobi (blocks ≈ 30-100
unknowns) setup a few seconds, apply ≈ 50 ms.

## Limitations / notes

* ILU(0) triangular solves are sequential unless the domain-decomposed variant is used.
* SAI computes one LS problem per row (patterns are not shared between the unknowns of a box);
  a box-wise variant sharing one QR per leaf box would be cheaper for very large problems.
* Constructors copy the near-field matrix into the factor storage (ILU, SAI when sparsified),
  so peak memory during setup is near-field + factor.
* `iterations` counts Krylov iterations, `matvecs` the true number of operator applications
  (one extra per restart / final true-residual check).
