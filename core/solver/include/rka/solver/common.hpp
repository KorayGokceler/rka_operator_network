#pragma once
// Common option / result types of the iterative solvers (core/solver).
#include <atomic>
#include <chrono>
#include <functional>
#include <vector>

namespace rka::solver {

// Progress callback: (iteration, relative residual) -> return false to abort the solve.
// `iteration` is 1-based (Krylov iterations completed so far); the residual is the cheap
// (implicit / recurrence) estimate, not a freshly computed true residual.
using ProgressCallback = std::function<bool(int iteration, double rel_residual)>;

struct SolverOptions {
  double tol = 1e-3;       // relative residual ||b - A x|| / ||b||
  int    max_iter = 1000;  // maximum Krylov iterations (matvecs inside the Arnoldi/BiCG loops)
  int    restart = 50;     // GMRES/FGMRES restart length m (ignored by BiCGStab)
  int    verbose = 0;      // 0 silent, 1 summary on stderr, 2 one line per iteration on stderr

  bool reorthogonalize = false;     // GMRES/FGMRES: second Gram-Schmidt pass (more robust, slower)
  bool use_initial_guess = true;    // true: x passed in is the initial guess (if size()==N);
                                    // false: always start from zero.
  bool verify_true_residual = true; // recompute ||b - A x|| when the implicit estimate says
                                    // "converged" (costs one extra matvec; keeps reports honest)

  ProgressCallback callback;                 // optional, may abort
  const std::atomic<bool>* stop_flag = nullptr;  // optional, checked every iteration
};

struct SolverResult {
  bool   converged = false;
  bool   cancelled = false;   // aborted by callback / stop flag
  bool   breakdown = false;   // numerical breakdown (BiCGStab rho/omega = 0, singular Hessenberg ...)
  int    iterations = 0;      // Krylov iterations (GMRES: one matvec each; BiCGStab: two each)
  int    matvecs = 0;         // total operator applications (incl. residual recomputations)
  int    precond_applies = 0; // total preconditioner applications
  double final_rel_residual = 1.0;  // TRUE relative residual when verify_true_residual (default)
  std::vector<double> residual_history;  // relative residual after each iteration (implicit)
  double seconds = 0.0;
};

namespace detail {
class Timer {
public:
  Timer() : t0_(std::chrono::steady_clock::now()) {}
  double seconds() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
  }
private:
  std::chrono::steady_clock::time_point t0_;
};
}  // namespace detail

}  // namespace rka::solver
