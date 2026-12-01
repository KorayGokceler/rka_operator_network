#pragma once
// BiCGStab (van der Vorst) with right preconditioning for complex non-Hermitian systems.
//  * Two matvecs and two preconditioner applications per iteration; short recurrences, so only
//    7 N-vectors (r, rhat, p, v, t, tmp, + x, b given) regardless of the iteration count.
//  * The recurrence residual drifts; when it signals convergence the TRUE residual is
//    recomputed (options.verify_true_residual). If the true residual is not small enough the
//    recurrences are restarted from the true residual.
#include <cmath>
#include <iostream>
#include <stdexcept>
#include "rka/linear_operator.hpp"
#include "rka/solver/common.hpp"
#include "rka/solver/vector_ops.hpp"

namespace rka::solver {

inline SolverResult bicgstab(const LinearOperator& A, const VectorXc& b, VectorXc& x,
                             const SolverOptions& opt = {}, const Preconditioner* M = nullptr) {
  detail::Timer timer;
  SolverResult res;
  const index_t n = A.size();
  if (b.size() != n) throw std::invalid_argument("bicgstab: size of b does not match operator");
  if (M && M->size() != n) throw std::invalid_argument("bicgstab: preconditioner size mismatch");

  if (!(opt.use_initial_guess && x.size() == n)) x = VectorXc::Zero(n);
  const double bnorm = vec::norm(b);
  if (bnorm == 0.0) {
    x.setZero();
    res.converged = true;
    res.final_rel_residual = 0.0;
    res.seconds = timer.seconds();
    return res;
  }
  auto stopped = [&]() { return opt.stop_flag && opt.stop_flag->load(std::memory_order_relaxed); };

  VectorXc r(n), rhat(n), p(n), v(n), t(n), tmp(n);
  auto apply_M = [&](const VectorXc& in) -> const VectorXc& {
    if (!M) return in;
    M->apply(in, tmp);
    ++res.precond_applies;
    return tmp;
  };
  auto apply_A = [&](const VectorXc& in, VectorXc& out) {
    A.apply(in, out);
    ++res.matvecs;
  };
  auto residual_into = [&](VectorXc& out) {  // out = b - A x
    if (vec::norm(x) == 0.0) {
      vec::copy(b, out);
    } else {
      apply_A(x, out);
      vec::sub(b, out, out);
    }
    return vec::norm(out) / bnorm;
  };

  double relres = residual_into(r);
  res.final_rel_residual = relres;
  if (relres <= opt.tol) {
    res.converged = true;
    res.seconds = timer.seconds();
    return res;
  }

  int it = 0;
  bool done = false;
  while (!done) {
    // (re)start of the BiCG recurrences from the current true residual r
    vec::copy(r, rhat);
    cplx rho(1.0), alpha(1.0), omega(1.0);
    bool first = true;
    int its_this_start = 0;
    bool implicit_conv = false;

    while (true) {
      if (it >= opt.max_iter) { done = true; break; }
      const cplx rho_new = vec::dot(rhat, r);
      if (std::abs(rho_new) < 1e-300 || (!first && (std::abs(omega) < 1e-300))) {
        res.breakdown = true;
        break;
      }
      if (first) {
        vec::copy(r, p);
      } else {
        const cplx beta = (rho_new / rho) * (alpha / omega);
        vec::bicg_direction(r, beta, omega, v, p);
      }
      const VectorXc& ph = apply_M(p);
      apply_A(ph, v);
      const cplx rv = vec::dot(rhat, v);
      if (std::abs(rv) < 1e-300) { res.breakdown = true; break; }
      alpha = rho_new / rv;
      vec::axpy(alpha, ph, x);
      vec::axpy(-alpha, v, r);  // r is now s
      ++it;
      ++its_this_start;
      first = false;
      rho = rho_new;

      double srel = vec::norm(r) / bnorm;
      if (srel <= opt.tol) {
        res.residual_history.push_back(srel);
        implicit_conv = true;
        if (opt.verbose >= 2) std::cerr << "[bicgstab] it " << it << " relres " << srel << " (half step)\n";
        if (opt.callback) opt.callback(it, srel);
        break;
      }
      const VectorXc& sh = apply_M(r);
      apply_A(sh, t);
      const double tt = std::real(vec::dot(t, t));
      if (tt == 0.0) { res.breakdown = true; res.residual_history.push_back(srel); break; }
      omega = vec::dot(t, r) / tt;
      vec::axpy(omega, sh, x);
      vec::axpy(-omega, t, r);
      relres = vec::norm(r) / bnorm;
      res.residual_history.push_back(relres);
      if (opt.verbose >= 2) std::cerr << "[bicgstab] it " << it << " relres " << relres << "\n";
      bool keep = true;
      if (opt.callback) keep = opt.callback(it, relres);
      if (relres <= opt.tol) { implicit_conv = true; break; }
      if (!keep || stopped()) {
        res.cancelled = true;
        done = true;
        break;
      }
    }
    res.iterations = it;
    if (res.cancelled) {
      res.final_rel_residual = relres;
      break;
    }
    if (implicit_conv && !opt.verify_true_residual) {
      res.converged = true;
      res.final_rel_residual = vec::norm(r) / bnorm;
      break;
    }
    // true residual (also provides the fresh residual for a restart)
    relres = residual_into(r);
    res.final_rel_residual = relres;
    if (opt.verbose >= 1 && !implicit_conv) std::cerr << "[bicgstab] restart, true relres " << relres << "\n";
    if (relres <= opt.tol) {
      res.converged = true;
      res.breakdown = false;
      break;
    }
    if (it >= opt.max_iter) break;
    if (its_this_start == 0) break;  // breakdown with no progress: restarting cannot help
    res.breakdown = false;           // recovered by restarting
  }
  res.seconds = timer.seconds();
  if (opt.verbose >= 1)
    std::cerr << "[bicgstab] " << (res.converged ? "converged" : "NOT converged") << " in " << res.iterations
              << " its (" << res.matvecs << " matvecs), relres " << res.final_rel_residual << ", "
              << res.seconds << " s\n";
  return res;
}

}  // namespace rka::solver
