#pragma once
// Restarted GMRES(m) and flexible GMRES(m) with right preconditioning.
//
//  * Right preconditioning: solves A M^{-1} u = b, x = M^{-1} u. The minimised residual is the
//    TRUE residual of the original system, so tol means ||b - A x|| / ||b|| in either variant.
//  * Modified Gram-Schmidt (optionally one reorthogonalisation pass), complex Givens rotations.
//  * Memory: (m+1) Arnoldi vectors (allocated lazily, so early convergence stays cheap) plus
//    one temporary (GMRES) or m extra preconditioned vectors (FGMRES). The operator output is
//    written directly into the next Arnoldi vector (no extra temporary).
//  * The initial residual uses x as initial guess; if x is exactly zero the matvec is skipped.
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "rka/linear_operator.hpp"
#include "rka/solver/common.hpp"
#include "rka/solver/vector_ops.hpp"

namespace rka::solver {
namespace detail {

template <bool Flexible>
SolverResult gmres_impl(const LinearOperator& A, const VectorXc& b, VectorXc& x,
                        const SolverOptions& opt, const Preconditioner* M) {
  Timer timer;
  SolverResult res;
  const index_t n = A.size();
  if (b.size() != n) throw std::invalid_argument("gmres: size of b does not match operator");
  if (M && M->size() != n) throw std::invalid_argument("gmres: preconditioner size mismatch");

  const bool have_guess = opt.use_initial_guess && x.size() == n;
  if (!have_guess) x = VectorXc::Zero(n);

  const double bnorm = vec::norm(b);
  if (bnorm == 0.0) {
    x.setZero();
    res.converged = true;
    res.final_rel_residual = 0.0;
    res.seconds = timer.seconds();
    return res;
  }
  const int max_iter = std::max(0, opt.max_iter);
  const int m = std::max(1, std::min(opt.restart > 0 ? opt.restart : 50, std::max(1, max_iter)));

  auto stopped = [&]() { return opt.stop_flag && opt.stop_flag->load(std::memory_order_relaxed); };
  auto precond = [&](const VectorXc& in, VectorXc& out) {
    if (out.size() != n) out.resize(n);
    M->apply(in, out);
    ++res.precond_applies;
  };

  std::vector<VectorXc> V;  // Arnoldi basis
  std::vector<VectorXc> Z;  // preconditioned basis (flexible only)
  V.reserve(m + 1);
  V.emplace_back(n);
  VectorXc ztmp;            // non-flexible preconditioned vector
  MatrixXc H = MatrixXc::Zero(m + 1, m);
  VectorXc g(m + 1), sn(m), y(m);
  std::vector<double> cs(m);

  // r = b - A x into V[0]
  auto true_residual = [&]() {
    if (vec::norm(x) == 0.0) {
      vec::copy(b, V[0]);
    } else {
      A.apply(x, V[0]);
      ++res.matvecs;
      vec::sub(b, V[0], V[0]);
    }
    return vec::norm(V[0]);
  };

  double beta = true_residual();
  double relres = beta / bnorm;
  res.final_rel_residual = relres;
  if (opt.verbose >= 2) std::cerr << "[gmres] initial relres " << relres << "\n";
  if (relres <= opt.tol) {
    res.converged = true;
    res.seconds = timer.seconds();
    return res;
  }

  int it = 0;
  while (true) {
    // ---- one Arnoldi cycle ----
    vec::scale(V[0], cplx(1.0 / beta, 0.0));
    g.setZero();
    g[0] = beta;
    H.setZero();
    const int len = std::min(m, max_iter - it);
    int k = 0;
    bool conv = false, abort = false, lucky = false;
    double implicit_rel = relres;

    for (int j = 0; j < len; ++j) {
      if (int(V.size()) < j + 2) V.emplace_back(n);
      const VectorXc* zin = &V[j];
      if (M) {
        if constexpr (Flexible) {
          if (int(Z.size()) < j + 1) Z.emplace_back(n);
          precond(V[j], Z[j]);
          zin = &Z[j];
        } else {
          precond(V[j], ztmp);
          zin = &ztmp;
        }
      } else if constexpr (Flexible) {
        if (int(Z.size()) < j + 1) Z.emplace_back(n);
        vec::copy(V[j], Z[j]);
        zin = &Z[j];
      }
      VectorXc& w = V[j + 1];
      A.apply(*zin, w);
      ++res.matvecs;

      // modified Gram-Schmidt (+ optional reorthogonalisation)
      for (int i = 0; i <= j; ++i) {
        const cplx h = vec::dot(V[i], w);
        H(i, j) = h;
        vec::axpy(-h, V[i], w);
      }
      if (opt.reorthogonalize) {
        for (int i = 0; i <= j; ++i) {
          const cplx h = vec::dot(V[i], w);
          H(i, j) += h;
          vec::axpy(-h, V[i], w);
        }
      }
      const double hn = vec::norm(w);
      double hcol = hn * hn;
      for (int i = 0; i <= j; ++i) hcol += std::norm(H(i, j));
      hcol = std::sqrt(hcol);
      H(j + 1, j) = hn;
      if (hn > 1e-14 * hcol) {
        vec::scale(w, cplx(1.0 / hn, 0.0));
      } else {
        lucky = true;  // (happy) breakdown: Krylov space is invariant
        H(j + 1, j) = 0.0;
      }

      // apply previous Givens rotations to the new column
      for (int i = 0; i < j; ++i) {
        const cplx t = cs[i] * H(i, j) + sn[i] * H(i + 1, j);
        H(i + 1, j) = -std::conj(sn[i]) * H(i, j) + cs[i] * H(i + 1, j);
        H(i, j) = t;
      }
      // new rotation eliminating H(j+1, j)
      {
        const cplx a = H(j, j), bb = H(j + 1, j);
        const double na = std::abs(a), nb = std::abs(bb);
        if (nb == 0.0) {
          cs[j] = 1.0;
          sn[j] = 0.0;
        } else if (na == 0.0) {
          cs[j] = 0.0;
          sn[j] = std::conj(bb) / nb;
          H(j, j) = nb;
        } else {
          const double nr = std::hypot(na, nb);
          cs[j] = na / nr;
          sn[j] = (a / na) * std::conj(bb) / nr;
          H(j, j) = (a / na) * nr;
        }
        H(j + 1, j) = 0.0;
        g[j + 1] = -std::conj(sn[j]) * g[j];
        g[j] = cs[j] * g[j];
      }
      ++it;
      k = j + 1;
      implicit_rel = std::abs(g[j + 1]) / bnorm;
      res.residual_history.push_back(implicit_rel);
      if (opt.verbose >= 2) std::cerr << "[gmres] it " << it << " relres " << implicit_rel << "\n";
      bool keep_going = true;
      if (opt.callback) keep_going = opt.callback(it, implicit_rel);
      if (implicit_rel <= opt.tol || lucky) {
        conv = true;
        break;
      }
      if (!keep_going || stopped()) {
        abort = true;
        break;
      }
    }

    // ---- solution update: back substitution + x += M^{-1} V y ----
    for (int i = k - 1; i >= 0; --i) {
      cplx s = g[i];
      for (int l = i + 1; l < k; ++l) s -= H(i, l) * y[l];
      y[i] = (std::abs(H(i, i)) > 0.0) ? s / H(i, i) : cplx(0.0);
    }
    if (k > 0) {
      if constexpr (Flexible) {
        vec::lincomb(Z, y, k, x, true);
      } else if (M) {
        // V[k] (the last Arnoldi vector) is dead after the cycle: use it as scratch for V y.
        vec::lincomb(V, y, k, V[k], false);
        precond(V[k], ztmp);
        vec::axpy(cplx(1.0), ztmp, x);
      } else {
        vec::lincomb(V, y, k, x, true);
      }
    }

    res.iterations = it;
    if (abort) {
      res.cancelled = true;
      res.final_rel_residual = implicit_rel;
      break;
    }
    if (conv && !opt.verify_true_residual && !lucky) {
      res.converged = true;
      res.final_rel_residual = implicit_rel;
      break;
    }
    // true residual at restart / end
    beta = true_residual();
    relres = beta / bnorm;
    res.final_rel_residual = relres;
    if (opt.verbose >= 1 && opt.verbose < 2) std::cerr << "[gmres] cycle end, it " << it << " true relres " << relres << "\n";
    if (relres <= opt.tol) {
      res.converged = true;
      break;
    }
    if (lucky || it >= max_iter) {
      res.breakdown = lucky;
      break;
    }
    if (stopped()) {
      res.cancelled = true;
      break;
    }
  }
  res.seconds = timer.seconds();
  if (opt.verbose >= 1)
    std::cerr << "[gmres] " << (res.converged ? "converged" : "NOT converged") << " in " << res.iterations
              << " its, relres " << res.final_rel_residual << ", " << res.seconds << " s\n";
  return res;
}

}  // namespace detail

// Restarted GMRES(m), right preconditioning (M may be nullptr). x: in = initial guess
// (if size()==N and options.use_initial_guess), out = solution.
inline SolverResult gmres(const LinearOperator& A, const VectorXc& b, VectorXc& x,
                          const SolverOptions& opt = {}, const Preconditioner* M = nullptr) {
  return detail::gmres_impl<false>(A, b, x, opt, M);
}

// Flexible GMRES(m): M may change from iteration to iteration (e.g. an inner iterative solve).
inline SolverResult fgmres(const LinearOperator& A, const VectorXc& b, VectorXc& x,
                           const SolverOptions& opt = {}, const Preconditioner* M = nullptr) {
  return detail::gmres_impl<true>(A, b, x, opt, M);
}

}  // namespace rka::solver
